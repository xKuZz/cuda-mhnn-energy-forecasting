#include "eq_optimizer.cuh"


#include <cub/cub.cuh>

#include <iostream>


template <int pool_size>
__global__ void select_my_concentration(curandState* states, int* d_selected_concentration, int population_size, float* r) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < population_size) {
		d_selected_concentration[id] = (int)((pool_size + 1) * curand_uniform(&states[id]));
		r[id] = curand_uniform(&states[id]);
		r[population_size + id] = curand_uniform(&states[id]);
	}
}

template <int pool_size>
__global__ void unique_sorted_pool(float* d_fitness_sorted, int* d_fitness_index_sorted, int* d_fitness_index_unique, float* d_fitness_unique, int population_size) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < pool_size) {
		float previous_fitness = INFINITY;
		int n_uniques = 0;
		int my_unique_id;
		for (int i = 0; i < population_size && n_uniques < id + 1; ++i)
			if (d_fitness_sorted[d_fitness_index_sorted[i]] != previous_fitness) {
				n_uniques++;
				my_unique_id = d_fitness_index_sorted[i];
				previous_fitness = d_fitness_sorted[my_unique_id];
			}

		if (n_uniques == id + 1) {
			d_fitness_index_unique[id] = my_unique_id;
			d_fitness_unique[id] = previous_fitness;
		}
		else {
			d_fitness_index_unique[id] = -1;
		}
	}
}


template<int pool_size>
__global__ void best_to_concentration_pool(float* d_population, float* d_concentration_pool, float* d_fitness, int* d_fitness_index_unique, float* d_fitness_unique,  int population_size, int individual_size) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;

	if (id < pool_size && d_fitness_index_unique[id] != -1) {
		d_fitness[population_size + id] = d_fitness_unique[id];
	}

	if (id < individual_size) {
		float my_data[pool_size];
		float my_avg = 0.0;

		for (int i = 0; i < pool_size; ++i) {
			if (d_fitness_index_unique[i] == -1)
				my_data[i] = d_concentration_pool[i * individual_size + id];
			else if (d_fitness_index_unique[i] < population_size)
				my_data[i] = d_population[d_fitness_index_unique[i] * individual_size + id];
			else
				my_data[i] = d_concentration_pool[(d_fitness_index_unique[i] - population_size) * individual_size + id];
			my_avg += my_data[i];
		}

		for (int i = 0; i < pool_size; ++i)
			d_concentration_pool[i * individual_size + id] = my_data[i];
		d_concentration_pool[pool_size * individual_size + id] = my_avg / pool_size;
	}

}

__global__ void elementwise_eqoptimizer_kernel(float* d_population, float* d_concentration_pool, int* d_selected_concentration, curandState* d_states, float* r_rand, int population_size, int individual_size, float a1, float a2, float gp, float t) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < population_size * individual_size) {
		int my_pop_id = id / individual_size;
		int my_feat_id = id % individual_size;

		int c_id = d_selected_concentration[my_pop_id];
		float lambda = curand_uniform(&d_states[id]);
		float r = curand_uniform(&d_states[id]);
		float r1 = r_rand[my_pop_id];
		float r2 = r_rand[my_pop_id + population_size];

		int sign = (r - 0.5 >= 0) ? 1 : 0;
		
		float f = a1 * sign * (expf(-lambda * t) - 1);
		float gcp = (r2 >= gp) ? 0.5 * r1 : 0;
		float my_data_eq = d_concentration_pool[c_id * individual_size + my_feat_id];
		float my_data = d_population[my_pop_id * individual_size + my_feat_id];

		float g0 = gcp * (my_data_eq-lambda * my_data);
		float g = g0 * f;

		d_population[my_pop_id * individual_size + my_feat_id] = my_data_eq + (my_data - my_data_eq) * f + g / lambda * (1 - f);
	}
}


EquilibriumOptimizer::EquilibriumOptimizer(NN* my_nn, float a1, float a2, float gp, int base_seed, int block_size)
{
	start_clock = high_resolution_clock::now();
	this->a1 = a1;
	this->a2 = a2;
	this->gp = gp;
	this->base_seed = base_seed;
	this->my_nn = my_nn;
	this->block_size = block_size;

	my_nn->expandFitnessPointer(pool_size);
	this->d_fitness_expanded = my_nn->getFitness();
	this->n_neural_networks = my_nn->getNNeuralNetworks();
	this->one_nn_trainable_parameters = my_nn->getOneNNTrainableParameters();
	this->d_population = my_nn->getTrainableParameters();

	CUDA_CALL(cudaMalloc((void**)&d_concentration_pool, (pool_size + 1) * one_nn_trainable_parameters * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_states, n_neural_networks * one_nn_trainable_parameters * sizeof(curandState)));
	
	CUDA_CALL(cudaMalloc((void**)&d_pbest_fitness, n_neural_networks * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_pbest, n_neural_networks * one_nn_trainable_parameters * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_fitness_expanded_sorted, (pool_size + n_neural_networks) * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_fitness_index, (pool_size + n_neural_networks) * sizeof(int)));
	CUDA_CALL(cudaMalloc((void**)&d_fitness_index_sorted, (pool_size + n_neural_networks) * sizeof(int)));
	CUDA_CALL(cudaMalloc((void**)&d_selected_concentration, n_neural_networks * sizeof(int)));
	CUDA_CALL(cudaMalloc((void**)&d_pbest_mask, n_neural_networks * sizeof(bool)));

	CUDA_CALL(cudaMalloc((void**)&d_fitness_index_unique, pool_size * sizeof(int)));
	CUDA_CALL(cudaMalloc((void**)&d_fitness_unique, pool_size * sizeof(float)));

	CUDA_CALL(cudaMalloc((void**)&d_r_rand, n_neural_networks * 2 * sizeof(float)));

	std::vector<int> aux(pool_size + n_neural_networks);
	for (int i = 0; i < pool_size + n_neural_networks; i++)
		aux[i] = i;


	CUDA_CALL(cudaMemcpy(d_fitness_index, aux.data(), aux.size()*sizeof(int), cudaMemcpyHostToDevice));
	
	CUDA_CALL(cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes,
		d_fitness_expanded, d_fitness_expanded_sorted, d_fitness_index, d_fitness_index_sorted, pool_size + n_neural_networks));


	CUDA_CALL(cudaMalloc(&d_temp_storage, temp_storage_bytes));

	this->n_blocks = (int)ceil((n_neural_networks * one_nn_trainable_parameters * 1.0f) / block_size);

	setup_kernel << <n_blocks, block_size >>> (d_states, n_neural_networks * one_nn_trainable_parameters, base_seed);


}

float EquilibriumOptimizer::run(int n_evaluations) {
	
	int n_blocks_concentration_pool = (int)ceil((one_nn_trainable_parameters * 1.0f) / block_size);
	int n_blocks_curand_pool = (int)ceil((n_neural_networks * 1.0f) / block_size);
	dim3 blocks_pbest(n_neural_networks, n_blocks_concentration_pool);

	int n_gens = (n_evaluations - n_neural_networks) / n_neural_networks;
	for (int i = 0; i < n_gens; ++i) {

		//std::cout << "Ejecutando generación" << i + 1 << " " << duration.count() << std::endl;
		my_nn->updateFitness();

		if (i == 0) {
			CUDA_CALL(cudaMemcpy(d_pbest_fitness, d_fitness_expanded, n_neural_networks * sizeof(float), cudaMemcpyDeviceToDevice));
			CUDA_CALL(cudaMemcpy(d_pbest, d_population, n_neural_networks * one_nn_trainable_parameters * sizeof(float), cudaMemcpyDeviceToDevice));
		}
		else {
			memory_saving_fitness_update << <n_blocks_curand_pool, block_size >> > (d_fitness_expanded, d_pbest_fitness, d_pbest_mask, n_neural_networks);
			memory_saving_features_update << < n_blocks, block_size >> > (d_population, d_pbest, d_pbest_mask, n_neural_networks, one_nn_trainable_parameters);
		}
		CUDA_CALL(cudaDeviceSynchronize());


		CUDA_CALL(cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes,
			d_fitness_expanded, d_fitness_expanded_sorted, d_fitness_index, d_fitness_index_sorted, pool_size + n_neural_networks));

		unique_sorted_pool<4> << <1, 32 >> > (d_fitness_expanded_sorted, d_fitness_index_sorted, d_fitness_index_unique, d_fitness_unique, n_neural_networks);
		//float best_fitness[4];
		//CUDA_CALL(cudaMemcpy(&best_fitness, d_fitness_expanded_sorted, 4* sizeof(float), cudaMemcpyDeviceToHost));

		//std::cout << "Mejor fitness actual" << best_fitness[0] << "\t" << best_fitness[1] << "\t" << best_fitness[2] << "\t" << best_fitness[3] << std::endl;
		best_to_concentration_pool<4> << <n_blocks_concentration_pool, block_size >> > (d_population, d_concentration_pool, d_fitness_expanded, d_fitness_index_unique, d_fitness_unique, n_neural_networks, one_nn_trainable_parameters);
		select_my_concentration<4> << <n_blocks_curand_pool, block_size >> > (d_states, d_selected_concentration, n_neural_networks, d_r_rand);
		float t = std::pow((1 - ((i+1) / n_gens)), a2 * ((i+1) / n_gens));
		elementwise_eqoptimizer_kernel<<<n_blocks, block_size>>>(d_population, d_concentration_pool, d_selected_concentration, d_states, d_r_rand, n_neural_networks, one_nn_trainable_parameters, a1, a2, gp, t);

		CUDA_CALL(cudaDeviceSynchronize());

	}
	my_nn->updateFitness();
	auto stop = high_resolution_clock::now();
	return duration_cast<milliseconds>(stop - start_clock).count();
	//my_nn->saveData("fitnessunsorted.txt", d_fitness_expanded, n_neural_networks + pool_size);
	//my_nn->saveData("fitnesssorted.txt", d_fitness_expanded_sorted, n_neural_networks + pool_size);
	//my_nn->saveData("fitnessindex.txt", d_fitness_index, n_neural_networks + pool_size);
	//my_nn->saveData("fitnessindexsorted.txt", d_fitness_index_sorted, n_neural_networks + pool_size);
	//my_nn->saveData("concentrationpool.txt", d_concentration_pool, (pool_size+1)*one_nn_trainable_parameters);
	//my_nn->saveData("population.txt", d_population, n_neural_networks * one_nn_trainable_parameters);

}

float EquilibriumOptimizer::run_memetic(int n_evaluations, float memetic_percent)
{
	int n_blocks_concentration_pool = (int)ceil((one_nn_trainable_parameters * 1.0f) / block_size);
	int n_blocks_curand_pool = (int)ceil((n_neural_networks * 1.0f) / block_size);
	dim3 blocks_pbest(n_neural_networks, n_blocks_concentration_pool);

	int n_gens = (n_evaluations - n_neural_networks) / (n_neural_networks*3);
	for (int i = 0; i < n_gens; ++i) {

		//std::cout << "Ejecutando generación" << i + 1 << " de "  << "" << duration.count() << std::endl;
		my_nn->updateFitness();

		if (i == 0) {
			CUDA_CALL(cudaMemcpy(d_pbest_fitness, d_fitness_expanded, n_neural_networks * sizeof(float), cudaMemcpyDeviceToDevice));
			CUDA_CALL(cudaMemcpy(d_pbest, d_population, n_neural_networks * one_nn_trainable_parameters * sizeof(float), cudaMemcpyDeviceToDevice));
		}
		else {
			memory_saving_fitness_update << <n_blocks_curand_pool, block_size >> > (d_fitness_expanded, d_pbest_fitness, d_pbest_mask, n_neural_networks);
			memory_saving_features_update << < n_blocks, block_size >> > (d_population, d_pbest, d_pbest_mask, n_neural_networks, one_nn_trainable_parameters);
		}
		CUDA_CALL(cudaDeviceSynchronize());


		CUDA_CALL(cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes,
			d_fitness_expanded, d_fitness_expanded_sorted, d_fitness_index, d_fitness_index_sorted, pool_size + n_neural_networks));

		unique_sorted_pool<4> << <1, 32 >> > (d_fitness_expanded_sorted, d_fitness_index_sorted, d_fitness_index_unique, d_fitness_unique, n_neural_networks);
		//float best_fitness[4];
		//CUDA_CALL(cudaMemcpy(&best_fitness, d_fitness_expanded_sorted, 4* sizeof(float), cudaMemcpyDeviceToHost));

		//std::cout << "Mejor fitness actual" << best_fitness[0] << "\t" << best_fitness[1] << "\t" << best_fitness[2] << "\t" << best_fitness[3] << std::endl;
		best_to_concentration_pool<4> << <n_blocks_concentration_pool, block_size >> > (d_population, d_concentration_pool, d_fitness_expanded, d_fitness_index_unique, d_fitness_unique, n_neural_networks, one_nn_trainable_parameters);
		select_my_concentration<4> << <n_blocks_curand_pool, block_size >> > (d_states, d_selected_concentration, n_neural_networks, d_r_rand);
		float t = std::pow((1 - ((i + 1) / n_gens)), a2 * ((i + 1) / n_gens));
		elementwise_eqoptimizer_kernel << <n_blocks, block_size >> > (d_population, d_concentration_pool, d_selected_concentration, d_states, d_r_rand, n_neural_networks, one_nn_trainable_parameters, a1, a2, gp, t);

		CUDA_CALL(cudaDeviceSynchronize());
		my_nn->backPropagationGradientDescent(0.001, 2);

	}
	my_nn->updateFitness();
	auto stop = high_resolution_clock::now();
	return duration_cast<milliseconds>(stop - start_clock).count();

}

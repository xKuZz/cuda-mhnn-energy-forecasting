#include "whale_optimization.cuh"

__global__ void setup_kernel_wo(curandState* states, int size, int seed) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < size)
		curand_init(seed, id, 0, &states[id]);
}

__global__ void generate_randoms_wo(curandState* states, float* d_population_randoms, int population_size, int individual_size, float a2) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < population_size) { // p in [0, 1]
		d_population_randoms[id] = curand_uniform(&states[id]);
	}
	else if (id < population_size * 2) // r1
		d_population_randoms[id] = curand_uniform(&states[id]);
	else if (id < population_size * 3) // r2
		d_population_randoms[id] = curand_uniform(&states[id]);
	else if (id < population_size * 4) // l (a2-1) * random in [0, 1] + 1 according to the authors MATLAB, paper says in [-1, 1]
		d_population_randoms[id] = curand_uniform(&states[id]) * (a2 - 1) + 1;
	else if (id < population_size * 5) // Xrand in [0, population_size]
		d_population_randoms[id] = curand_uniform(&states[id]) * population_size;

}



__global__ void whale_optimizer_gen(float* d_population, float* d_old_population, float* d_population_random, cub::KeyValuePair<int, float>* d_best_individual, float a, int individual_size, int population_size, float b = 1.0) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < individual_size * population_size) {
		int my_individual_id = id / individual_size;
		int my_feature_id = id % individual_size;

		float A = 2 * a * d_population_random[population_size * 1 + my_individual_id] - a;
		float C = 2 * a * d_population_random[population_size * 2 + my_individual_id];

		float my_prey_feature;
		float my_actual_feature = d_old_population[id];

		if (d_population_random[my_individual_id] < 0.5) {
			int idx_prey = (abs(A >= 1)) ? d_population_random[population_size * 4 + my_individual_id] : d_best_individual[0].key;
			my_prey_feature = d_old_population[idx_prey * individual_size + my_feature_id];
			float D = abs(C * my_prey_feature - my_actual_feature);
			d_population[id] = my_prey_feature - A * D;
		}
		else {
			my_prey_feature = d_old_population[d_best_individual[0].key * individual_size + my_feature_id];
			float l = d_population_random[population_size * 3 + my_individual_id];
			d_population[id] = abs(my_prey_feature - my_actual_feature) * exp(b * l) * cos(l * 2 * 3.141592654f) + my_prey_feature;
		}
	}
}

__global__ void whale_optimizer_gen_v2(float* const __restrict__ d_population,
	                                   float* const __restrict__ d_old_population, 
	                                   const float* const __restrict__ d_population_random, 
	                                   const float* const __restrict__ d_best_individual,
	                                   float a, int individual_size, int population_size, int b = 1.0) {
	
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < individual_size * population_size) {
		int my_individual_id = id / individual_size;
		int my_feature_id = id % individual_size;

		float A = 2 * a * d_population_random[population_size * 1 + my_individual_id] - a;
		float C = 2 * a * d_population_random[population_size * 2 + my_individual_id];

		float my_prey_feature = d_best_individual[my_feature_id];
		float my_actual_feature = d_old_population[id];

		if (d_population_random[my_individual_id] < 0.5) {
			if (abs(A >= 1))
				my_prey_feature = d_population_random[population_size * 4 + my_individual_id];
			float D = abs(C * my_prey_feature - my_actual_feature);
			d_population[id] = my_prey_feature - A * D;
		}
		else {
			float l = d_population_random[population_size * 3 + my_individual_id];
			d_population[id] = abs(my_prey_feature - my_actual_feature) * exp(b * l) * cos(l * 2 * 3.141592654f) + my_prey_feature;
		}
	}
}

__global__ void first_best_copy(const float* const __restrict__ d_population,
	                            const float* const __restrict__ d_fitness,
	                            const cub::KeyValuePair<int, float>* const cub_best,
	                            float* const __restrict__ d_best_ind,
	                            float* const __restrict__ d_best_fit,
	                            int individual_size) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;

	if (id < individual_size) {
		d_best_ind[id] = d_population[cub_best[0].key * individual_size + id];
	}
	if (id == 0) {
		d_best_fit[0] = cub_best[0].value;
	}
}

__global__ void update_if_best(const float* const __restrict__ d_population,
	                           const cub::KeyValuePair<int, float>* const cub_best,
	                           float* const __restrict__ d_best_ind,
	                           float* const __restrict__ d_best_fit,
	                           int individual_size) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < individual_size && cub_best[0].value < d_best_fit[0]) {
		d_best_ind[id] = d_population[cub_best[0].key * individual_size + id];
		if (id == 0) {
			d_best_fit[0] = cub_best[0].value;
		}
	}

}



WhaleOptimization::WhaleOptimization(NN* my_nn, int base_seed, int block_size)
{
	start_clock = high_resolution_clock::now();
	this->base_seed = base_seed;
	this->my_nn = my_nn;
	this->block_size = block_size;

	individual_size = my_nn->getOneNNTrainableParameters();
	population_size = my_nn->getNNeuralNetworks();
	d_fitness = my_nn->getFitness();
	d_population = my_nn->getTrainableParameters();

	CUDA_CALL(cudaMalloc((void**)&d_states, population_size * 5 * sizeof(curandState)));
	CUDA_CALL(cudaMalloc((void**)&d_best_individual, sizeof(cub::KeyValuePair<int, float>)));
	CUDA_CALL(cudaMalloc((void**)&d_population_random, population_size * 5 * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_old_population, population_size * individual_size * sizeof(float)));

	CUDA_CALL(cudaMalloc((void**)&d_best_individual_v2, individual_size * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_best_fitness, 1 * sizeof(float)));

	n_blocks_curand = (int)ceil((population_size * 5 * 1.0f) / block_size);

	setup_kernel_wo << <n_blocks_curand, block_size >> > (d_states, population_size * 5, base_seed);

	CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness, d_best_individual, population_size));
	// Allocate temporary storage
	CUDA_CALL(cudaMalloc(&d_temp_storage, temp_storage_bytes));
	n_blocks = (int)ceil((population_size * individual_size * 1.0f) / block_size);
}



float WhaleOptimization::run(int n_evaluations)
{
	int n_blocks_firstcopy = (int)ceil((individual_size * 1.0f) / block_size);
	int n_gens = (n_evaluations - population_size) / population_size;
	CUDA_CALL(cudaDeviceSynchronize());
	for (int i = 0; i < n_gens; ++i) {
		float a = 2 - (i + 1) * (2.0 / n_gens);
		float a2 = -1 + (i + 1) * (-1.0 / n_gens);
		CUDA_CALL(cudaDeviceSynchronize());
		my_nn->updateFitness();
		CUDA_CALL(cudaDeviceSynchronize());
		CUDA_CALL(cudaDeviceSynchronize());
		CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness, d_best_individual, population_size));
		CUDA_CALL(cudaMemcpy(d_old_population, d_population, population_size * individual_size * sizeof(float), cudaMemcpyDeviceToDevice));
		if (i == 0) {
			first_best_copy << <n_blocks_firstcopy, block_size >> > (d_population, d_fitness, d_best_individual, d_best_individual_v2, d_best_fitness, individual_size);
		}
		else {
			update_if_best << <n_blocks_firstcopy, block_size >> > (d_population, d_best_individual, d_best_individual_v2, d_best_fitness, individual_size);
		}
		generate_randoms_wo << < n_blocks_curand, block_size >> > (d_states, d_population_random, population_size, individual_size, a2);
		whale_optimizer_gen_v2 << <n_blocks, block_size >> > (d_population, d_old_population, d_population_random, d_best_individual_v2, a, individual_size, population_size);
	}
	my_nn->updateFitness();
	auto stop = high_resolution_clock::now();
	return duration_cast<milliseconds>(stop - start_clock).count();
}


float WhaleOptimization::run_memetic(int n_evaluations, float memetic_percent) {

	int n_blocks_firstcopy = (int)ceil((individual_size * 1.0f) / block_size);
	int n_gens = (n_evaluations - population_size) / (population_size*3);
	CUDA_CALL(cudaDeviceSynchronize());
	for (int i = 0; i < n_gens; ++i) {
		float a = 2 - (i + 1) * (2.0 / n_gens);
		float a2 = -1 + (i + 1) * (-1.0 / n_gens);
		CUDA_CALL(cudaDeviceSynchronize());
		my_nn->updateFitness();
		CUDA_CALL(cudaDeviceSynchronize());
		CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness, d_best_individual, population_size));
		CUDA_CALL(cudaMemcpy(d_old_population, d_population, population_size * individual_size * sizeof(float), cudaMemcpyDeviceToDevice));
		if (i == 0) {
			first_best_copy << <n_blocks_firstcopy, block_size >> > (d_population, d_fitness, d_best_individual, d_best_individual_v2, d_best_fitness, individual_size);
		}
		else {
			update_if_best << <n_blocks_firstcopy, block_size >> > (d_population, d_best_individual, d_best_individual_v2, d_best_fitness, individual_size);
		}
		generate_randoms_wo << < n_blocks_curand, block_size >> > (d_states, d_population_random, population_size, individual_size, a2);
		whale_optimizer_gen_v2 << <n_blocks, block_size >> > (d_population, d_old_population, d_population_random, d_best_individual_v2, a, individual_size, population_size);
		my_nn->updateFitness();
		CUDA_CALL(cudaDeviceSynchronize());
		my_nn->backPropagationGradientDescent(0.001, 2);
	}
	CUDA_CALL(cudaMemcpy(d_best_individual_v2, d_population,  individual_size * sizeof(float), cudaMemcpyDeviceToDevice));
	my_nn->updateFitness();
	auto stop = high_resolution_clock::now();
	return duration_cast<milliseconds>(stop - start_clock).count();
}
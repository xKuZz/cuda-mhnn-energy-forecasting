#include "pso.cuh"

PSO::PSO(NN* myNN, int base_seed, int block_size, float c1, float c2, float W)
{
	start_clock = high_resolution_clock::now();
	this->myNN = myNN;
	this->base_seed = base_seed;
	this->block_size = block_size;
	this->c1 = c1;
	this->c2 = c2;
	this->W = W;

	this->d_population = myNN->getTrainableParameters();
	this->d_fitness = myNN->getFitness();
	this->individual_size = myNN->getOneNNTrainableParameters();
	this->population_size = myNN->getNNeuralNetworks();


	CUDA_CALL(cudaMalloc(&d_states, individual_size * population_size * sizeof(curandState)));
	CUDA_CALL(cudaMalloc(&d_velocities, individual_size * population_size * sizeof(float)));
	CUDA_CALL(cudaMalloc(&d_fitness_pbest, population_size * sizeof(float)));

	CUDA_CALL(cudaMalloc(&d_pbest, individual_size * population_size * sizeof(float)));
	CUDA_CALL(cudaMalloc(&d_gbest, 1 * sizeof(cub::KeyValuePair<int, float>)));

	CUDA_CALL(cudaMemset(d_velocities, 0, individual_size * population_size * sizeof(float)));
	this->n_blocks = (int)ceil((population_size * individual_size * 1.0f) / block_size);

	setup_kernel << <n_blocks, block_size >> > (d_states, population_size * individual_size, base_seed);

	CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness_pbest, d_gbest, population_size));
	// Allocate temporary storage for Predator ArgMin
	CUDA_CALL(cudaMalloc(&d_temp_storage, temp_storage_bytes));

}


__global__ void update_velocity(float* d_velocities, float* d_population, float* d_pbest, cub::KeyValuePair<int, float>* d_gbest, curandState* d_states, int individual_size, 
	                            int population_size, float W, float c1, float c2, float lower_bound=-1, float upper_bound=1) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;

	if (id < population_size * individual_size) {
		int my_feature = id % individual_size;
		float r1 = curand_uniform(&d_states[id]);
		float r2 = curand_uniform(&d_states[id]);

		float my_velocity = W * d_velocities[id] + c1 * r1 * (d_pbest[id] - d_population[id]) + c2 * r2 * (d_pbest[d_gbest->key * individual_size + my_feature] - d_population[id]);
	
		if (my_velocity > upper_bound)
			my_velocity = upper_bound;
		else if (my_velocity < lower_bound)
			my_velocity = lower_bound;
		d_velocities[id] = my_velocity;
	}
}

__global__ void update_position(float* d_positions, float* d_velocities, int individual_size, int population_size, float lower_bound=-1, float upper_bound=1) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;

	if (id < population_size * individual_size) {
		float my_new_pos = d_positions[id] + d_velocities[id];
		if (my_new_pos > upper_bound)
			my_new_pos = upper_bound;
		else if (my_new_pos < lower_bound)
			my_new_pos = lower_bound;
		d_positions[id] = my_new_pos;
	}
}

float PSO::run(int n_evaluations)
{
	myNN->updateFitness();
	CUDA_CALL(cudaMemcpy(d_pbest, d_population, individual_size * population_size * sizeof(float), cudaMemcpyDeviceToDevice));
	CUDA_CALL(cudaMemcpy(d_fitness_pbest, d_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice));
	CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness_pbest, d_gbest, population_size));

	int n_blocks_pop = (int)ceil((population_size * 1.0f) / (block_size*1.0f));
	int n_gens = (n_evaluations - population_size) / population_size;

	#ifndef _SERVER_MODE
	cub::KeyValuePair<int, float>* h_gbest = new cub::KeyValuePair<int, float>;
    #endif

	float current_w = 0.9; // Do decay?
	for (int i = 0; i < n_gens; ++i) {
		// Velocity
		update_velocity<<<n_blocks, block_size>>> (d_velocities, d_population, d_pbest, d_gbest, d_states, individual_size, population_size, W, c1, c2);
		// Position
		update_position<<<n_blocks, block_size>>> (d_population, d_velocities, individual_size, population_size);
		/*
		myNN->saveData("pop.txt", d_population, individual_size * population_size);
		myNN->saveData("oldpop.txt", d_pbest, individual_size * population_size);
		myNN->saveData("velocities.txt", d_velocities, individual_size * population_size);
		myNN->saveData("fitness_before.txt", d_fitness, population_size);
		*/

		CUDA_CALL(cudaDeviceSynchronize());
		// Update Fitness
		myNN->updateFitness();
		CUDA_CALL(cudaDeviceSynchronize());
		//myNN->saveData("fitness_after.txt", d_fitness, population_size);
		

		//exit(-2);
		// PBestPop
		pbest_population_update<<<n_blocks, block_size>>>(d_population, d_pbest, d_fitness, d_fitness_pbest, population_size, individual_size);
		// PBestFitness
		pbest_fitness_update << <n_blocks_pop, block_size >> > (d_fitness, d_fitness_pbest, population_size);


		CUDA_CALL(cudaDeviceSynchronize());
		// GBest update
		CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness_pbest, d_gbest, population_size));
		//myNN->saveData("fitness_pbest.txt", d_fitness_pbest, population_size);
		//exit(-2);
		CUDA_CALL(cudaDeviceSynchronize());

		#ifndef _SERVER_MODE
		CUDA_CALL(cudaMemcpy(h_gbest, d_gbest, sizeof(cub::KeyValuePair<int, float>), cudaMemcpyDeviceToHost));
		std::cout << "Generation " << i << " Fitness" << h_gbest->value << std::endl;
		#endif

	}
	#ifndef _SERVER_MODE
	delete h_gbest;
	#endif

	auto stop = high_resolution_clock::now();
	return duration_cast<milliseconds>(stop - start_clock).count();
}

float PSO::run_memetic(int n_evaluations)
{
	myNN->updateFitness();
	CUDA_CALL(cudaMemcpy(d_pbest, d_population, individual_size * population_size * sizeof(float), cudaMemcpyDeviceToDevice));
	CUDA_CALL(cudaMemcpy(d_fitness_pbest, d_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice));
	CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness_pbest, d_gbest, population_size));

	int n_blocks_pop = (int)ceil((population_size * 1.0f) / (block_size * 1.0f));
	int n_gens = (n_evaluations - population_size) / (population_size * 3);

#ifndef _SERVER_MODE
	cub::KeyValuePair<int, float>* h_gbest = new cub::KeyValuePair<int, float>;
#endif

	float current_w = 0.9; // Do decay?
	for (int i = 0; i < n_gens; ++i) {
		// Velocity
		update_velocity << <n_blocks, block_size >> > (d_velocities, d_population, d_pbest, d_gbest, d_states, individual_size, population_size, W, c1, c2);
		// Position
		update_position << <n_blocks, block_size >> > (d_population, d_velocities, individual_size, population_size);
		/*
		myNN->saveData("pop.txt", d_population, individual_size * population_size);
		myNN->saveData("oldpop.txt", d_pbest, individual_size * population_size);
		myNN->saveData("velocities.txt", d_velocities, individual_size * population_size);
		myNN->saveData("fitness_before.txt", d_fitness, population_size);
		*/

		CUDA_CALL(cudaDeviceSynchronize());
		// Update Fitness
		myNN->updateFitness();
		CUDA_CALL(cudaDeviceSynchronize());
		myNN->backPropagationGradientDescent(0.001, 2);
		CUDA_CALL(cudaDeviceSynchronize());
		myNN->updateFitness();
		CUDA_CALL(cudaDeviceSynchronize());
		//myNN->saveData("fitness_after.txt", d_fitness, population_size);


		//exit(-2);
		// PBestPop
		pbest_population_update << <n_blocks, block_size >> > (d_population, d_pbest, d_fitness, d_fitness_pbest, population_size, individual_size);
		// PBestFitness
		pbest_fitness_update << <n_blocks_pop, block_size >> > (d_fitness, d_fitness_pbest, population_size);


		CUDA_CALL(cudaDeviceSynchronize());
		// GBest update
		CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness_pbest, d_gbest, population_size));
		//myNN->saveData("fitness_pbest.txt", d_fitness_pbest, population_size);
		//exit(-2);
		CUDA_CALL(cudaDeviceSynchronize());

#ifndef _SERVER_MODE
		CUDA_CALL(cudaMemcpy(h_gbest, d_gbest, sizeof(cub::KeyValuePair<int, float>), cudaMemcpyDeviceToHost));
		std::cout << "Generation " << i << " Fitness" << h_gbest->value << std::endl;
#endif

	}
#ifndef _SERVER_MODE
	delete h_gbest;
#endif

	auto stop = high_resolution_clock::now();
	return duration_cast<milliseconds>(stop - start_clock).count();
}

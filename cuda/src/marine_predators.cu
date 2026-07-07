#include "marine_predators.cuh"

__global__ void marinepreds_phase_one(float* d_preys, float* d_pbest, cub::KeyValuePair<int, float>* d_predator, curandState* d_states, int individual_size, int population_size, float P) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;

	if (id < individual_size * population_size) {
		float r = curand_uniform(&d_states[id]);
		float rb = curand_normal(&d_states[id]);

		int my_feature_id = id % individual_size;
		float stepsize = rb * (d_pbest[d_predator[0].key * individual_size + my_feature_id] - rb * d_preys[id]);
		d_preys[id] = d_preys[id] + P * r * stepsize;
	}
}

__global__ void marinepreds_phase_two(float* d_preys, float* d_pbest, cub::KeyValuePair<int, float>* d_predator, curandState* d_states, int individual_size, int population_size, float P, float CF) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;

	if (id < individual_size * population_size) {
		int my_feature_id = id % individual_size;
		int my_individual_id = id / individual_size;

		float my_elite = d_pbest[d_predator[0].key * individual_size + my_feature_id];
		float rb = curand_normal(&d_states[id]);

		if (my_individual_id < population_size / 2) {
			float r = curand_uniform(&d_states[id]);

			// Levy
			float beta = 1.5;
			float num = tgammaf(1 + beta) * sinf(3.141592654f * beta / 2.0);
			float den = tgammaf((1 + beta) / 2) * beta * powf(2.0, (beta - 1) / 2.0);
			float sigma_u = powf(num / den, 1.0 / beta);
			float u = curand_normal(&d_states[id]) * sigma_u;

			float rl = 0.05 * u / powf(abs(rb), (1.0 / beta));

			// Update
			float stepsize = rl * (my_elite - rl * d_preys[id]);
			d_preys[id] = d_preys[id] + P * r * stepsize;

		}
		else {
			float stepsize = rb * (rb * my_elite - d_preys[id]);
			d_preys[id] = my_elite + P * CF * stepsize;
		}
		
	}
}

__global__ void marinepreds_phase_three(float* d_preys, float* d_pbest, cub::KeyValuePair<int, float>* d_predator, curandState* d_states, int individual_size, int population_size, float P, float CF) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;

	if (id < individual_size * population_size) {
		int my_feature_id = id % individual_size;

		float my_elite = d_pbest[d_predator[0].key * individual_size + my_feature_id];
		float rb = curand_normal(&d_states[id]);

		float r = curand_uniform(&d_states[id]);

		// Levy
		float beta = 1.5;
		float num = tgammaf(1 + beta) * sinf(3.141592654f * beta / 2.0);
		float den = tgammaf((1 + beta) / 2) * beta * powf(2.0, (beta - 1) / 2.0);
		float sigma_u = powf(num / den, 1.0 / beta);
		float u = curand_normal(&d_states[id]) * sigma_u;

		float rl = 0.05 * u / powf(abs(rb), (1.0 / beta));

		// Update
		float stepsize = rl * (rl * my_elite - d_preys[id]);
		d_preys[id] = my_elite + P * CF * stepsize;

	}
}

__global__ void marinepreds_FADS_proximity(float* d_preys, curandState* d_states, int individual_size, int population_size, float FADs, float CF, float Xmin, float Xmax) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < individual_size * population_size) {
		if (curand_uniform(&d_states[id]) <= FADs) {
			d_preys[id] += CF * (Xmin + curand_uniform(&d_states[id]) * (Xmax - Xmin));
		}
	}
}

__global__ void marinepreds_FADS_jump(float* d_preys, float* d_pbest, int* d_keys_permute_out, curandState* d_states, int individual_size, int population_size, float FADs) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < individual_size * population_size) {
		int my_individual_id = id / individual_size;
		int my_feature_id = id % individual_size;

		float r = curand_uniform(&d_states[id]);
		d_preys[id] += (FADs * (1 - r) + r) * (d_pbest[d_keys_permute_out[my_individual_id] * individual_size + my_feature_id] - d_pbest[d_keys_permute_out[my_individual_id + population_size] * individual_size + my_feature_id]);
	}
}

MarinePredators::MarinePredators(NN* my_nn, int base_seed, int block_size, float FADs, float P, float Xmin, float Xmax) {
	start_clock = high_resolution_clock::now();
	// Parameters saving
	this->base_seed = base_seed;
	this->my_nn = my_nn;
	this->block_size = block_size;
	this->FADs = FADs;
	this->P = P;
	this->Xmin = Xmin;
	this->Xmax = Xmax;

	individual_size = my_nn->getOneNNTrainableParameters();
	population_size = my_nn->getNNeuralNetworks();
	d_fitness = my_nn->getFitness();
	d_preys = my_nn->getTrainableParameters();

	// CUDA Memory Allocation
	CUDA_CALL(cudaMalloc((void**)&d_fitness_pbest, population_size * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_pbest, population_size * individual_size * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_predator,  sizeof(cub::KeyValuePair<int, float>)));
	CUDA_CALL(cudaMalloc((void**)&d_states, population_size * individual_size * sizeof(curandState)));
	CUDA_CALL(cudaMalloc((void**)&d_pbest_mask, population_size * sizeof(bool)));
	n_blocks_elementwise_kernels = (int)ceil((population_size * individual_size * 1.0f) / block_size);
	n_blocks_individualwise_kernels = (int)ceil((population_size * 1.0f) / block_size);
	setup_kernel << <n_blocks_elementwise_kernels, block_size >> > (d_states, population_size * individual_size, base_seed);

	CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness, d_predator, population_size));
	// Allocate temporary storage for Predator ArgMin
	CUDA_CALL(cudaMalloc(&d_temp_storage, temp_storage_bytes));

	// Permutation Allocation

	num_items_permute = population_size * 2;
	num_segments_permute = 2;
	int h_offsets[2] = { 0, population_size };

	CUDA_CALL(cudaMalloc((void**)&d_keys_permute_in, num_items_permute * sizeof(int)));
	CUDA_CALL(cudaMalloc((void**)&d_keys_permute_out, num_items_permute * sizeof(int)));

	CUDA_CALL(cudaMalloc((void**)&d_values_permute_in, num_items_permute * sizeof(float)));
	CUDA_CALL(cudaMalloc((void**)&d_values_permute_out, num_items_permute * sizeof(float)));
	
	CUDA_CALL(cudaMalloc((void**)&d_permute_offsets, num_segments_permute * sizeof(float)));
	// Perm -> Host Segment 1
	std::vector<int> h_keys_permute_in(population_size * 2);
	for (int i = 0; i < population_size; i += 1) {
		h_keys_permute_in[i] = i;
	}

	// Segment 2
	for (int i = 0; i < population_size; i += 1) {
		h_keys_permute_in[population_size + i] = i;
	}

	CUDA_CALL(cudaMemcpy(d_keys_permute_in, h_keys_permute_in.data(), num_items_permute * sizeof(int), cudaMemcpyHostToDevice));
	CUDA_CALL(cudaMemcpy(d_permute_offsets, h_offsets, num_segments_permute * sizeof(int), cudaMemcpyHostToDevice));

	CUDA_CALL(cub::DeviceSegmentedRadixSort::SortPairs(d_temp_storage_permute, temp_storage_bytes_permute,
		d_keys_permute_in, d_keys_permute_out, d_values_permute_in, d_values_permute_out,
		num_items_permute, num_segments_permute, d_permute_offsets, d_permute_offsets + 1));
	CUDA_CALL(cudaMalloc(&d_temp_storage_permute, temp_storage_bytes_permute));

	CURAND_CALL(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));
	CURAND_CALL(curandSetPseudoRandomGeneratorSeed(gen, base_seed));
	
}

float MarinePredators::run(int n_evaluations) {

	std::random_device rd;
	std::mt19937 hgen(rd());
	hgen.seed(base_seed);
	std::uniform_real_distribution<float> dis(0, 1);
	auto start = high_resolution_clock::now();

	int n_gens = (n_evaluations - population_size) / (population_size * 2);
	for (int i = 0; i < n_gens; ++i) {
		float CF = std::pow(1 - i / n_gens, 2 * i / n_gens);
		keep_bounds<<<n_blocks_elementwise_kernels, block_size>>>(d_preys, individual_size * population_size);
		// Update Fitness
		CUDA_CALL(cudaDeviceSynchronize());
		my_nn->updateFitness();
		CUDA_CALL(cudaDeviceSynchronize());

		// Memory Saving
		if (i == 0) {
			CUDA_CALL(cudaMemcpy(d_fitness_pbest, d_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice));
			CUDA_CALL(cudaMemcpy(d_pbest, d_preys, population_size	* individual_size * sizeof(float), cudaMemcpyDeviceToDevice));
		}
		else {
			memory_saving_fitness_update << <n_blocks_individualwise_kernels, block_size >> > (d_fitness, d_fitness_pbest, d_pbest_mask, population_size);
			memory_saving_features_update << < n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_pbest_mask, population_size, individual_size);
		}
		// Find Elite
		CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness, d_predator, population_size));

		// Phase One
		if (i < n_gens / 3) {
			marinepreds_phase_one << <n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_predator, d_states, individual_size, population_size, P);
		}
		else if (i < (n_gens * 2) / 3) {
			marinepreds_phase_two << <n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_predator, d_states, individual_size, population_size, P, CF);
		}
		else {
			marinepreds_phase_three << <n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_predator, d_states, individual_size, population_size, P, CF);
		}

		// Update fitness again, memory saving, Find Elite and Apply FADs (this happens after predator update)
		keep_bounds << <n_blocks_elementwise_kernels, block_size >> > (d_preys, individual_size * population_size);
		CUDA_CALL(cudaDeviceSynchronize());
		my_nn->updateFitness();
		CUDA_CALL(cudaDeviceSynchronize());
		memory_saving_fitness_update << <n_blocks_individualwise_kernels, block_size >> > (d_fitness, d_fitness_pbest, d_pbest_mask, population_size);
		memory_saving_features_update << < n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_pbest_mask, population_size, individual_size);

		CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness, d_predator, population_size));

		// FADS

		// Create "permutation"

		if (dis(hgen) < FADs) {
			marinepreds_FADS_proximity<<<n_blocks_elementwise_kernels, block_size >>>(d_preys, d_states, individual_size, population_size, FADs, CF, Xmin, Xmax);
		}
		else {
			CURAND_CALL(curandGenerateUniform(gen, d_values_permute_in, num_items_permute));
			CUDA_CALL(cub::DeviceSegmentedRadixSort::SortPairs(d_temp_storage_permute, temp_storage_bytes_permute,
				d_keys_permute_in, d_keys_permute_out, d_values_permute_in, d_values_permute_out,
				num_items_permute, num_segments_permute, d_permute_offsets, d_permute_offsets + 1));
			marinepreds_FADS_jump << <n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_keys_permute_out, d_states, individual_size, population_size, FADs);
		}

	}

	auto stop = high_resolution_clock::now();
	auto duration = duration_cast<milliseconds>(stop - start);
	return duration.count();

}

float MarinePredators::run_memetic(int n_evaluations, float memetic_percent)
{
	std::random_device rd;
	std::mt19937 hgen(rd());
	hgen.seed(base_seed);
	std::uniform_real_distribution<float> dis(0, 1);
	auto start = high_resolution_clock::now();

	int n_gens = (n_evaluations - population_size) / (population_size * 4);
	for (int i = 0; i < n_gens; ++i) {
		float CF = std::pow(1 - i / n_gens, 2 * i / n_gens);
		keep_bounds << <n_blocks_elementwise_kernels, block_size >> > (d_preys, individual_size * population_size);
		// Update Fitness
		CUDA_CALL(cudaDeviceSynchronize());
		my_nn->updateFitness();
		CUDA_CALL(cudaDeviceSynchronize());

		// Memory Saving
		if (i == 0) {
			CUDA_CALL(cudaMemcpy(d_fitness_pbest, d_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice));
			CUDA_CALL(cudaMemcpy(d_pbest, d_preys, population_size * individual_size * sizeof(float), cudaMemcpyDeviceToDevice));
		}
		else {
			memory_saving_fitness_update << <n_blocks_individualwise_kernels, block_size >> > (d_fitness, d_fitness_pbest, d_pbest_mask, population_size);
			memory_saving_features_update << < n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_pbest_mask, population_size, individual_size);
		}
		// Find Elite
		CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness, d_predator, population_size));

		// Phase One
		if (i < n_gens / 3) {
			marinepreds_phase_one << <n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_predator, d_states, individual_size, population_size, P);
		}
		else if (i < (n_gens * 2) / 3) {
			marinepreds_phase_two << <n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_predator, d_states, individual_size, population_size, P, CF);
		}
		else {
			marinepreds_phase_three << <n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_predator, d_states, individual_size, population_size, P, CF);
		}

		// Update fitness again, memory saving, Find Elite and Apply FADs (this happens after predator update)
		keep_bounds << <n_blocks_elementwise_kernels, block_size >> > (d_preys, individual_size * population_size);
		CUDA_CALL(cudaDeviceSynchronize());
		my_nn->updateFitness();
		CUDA_CALL(cudaDeviceSynchronize());
		memory_saving_fitness_update << <n_blocks_individualwise_kernels, block_size >> > (d_fitness, d_fitness_pbest, d_pbest_mask, population_size);
		memory_saving_features_update << < n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_pbest_mask, population_size, individual_size);

		CUDA_CALL(cub::DeviceReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_fitness, d_predator, population_size));

		// FADS

		// Create "permutation"

		if (dis(hgen) < FADs) {
			marinepreds_FADS_proximity << <n_blocks_elementwise_kernels, block_size >> > (d_preys, d_states, individual_size, population_size, FADs, CF, Xmin, Xmax);
		}
		else {
			CURAND_CALL(curandGenerateUniform(gen, d_values_permute_in, num_items_permute));
			CUDA_CALL(cub::DeviceSegmentedRadixSort::SortPairs(d_temp_storage_permute, temp_storage_bytes_permute,
				d_keys_permute_in, d_keys_permute_out, d_values_permute_in, d_values_permute_out,
				num_items_permute, num_segments_permute, d_permute_offsets, d_permute_offsets + 1));
			marinepreds_FADS_jump << <n_blocks_elementwise_kernels, block_size >> > (d_preys, d_pbest, d_keys_permute_out, d_states, individual_size, population_size, FADs);
		}
		CUDA_CALL(cudaDeviceSynchronize());
		my_nn->updateFitness();
		CUDA_CALL(cudaDeviceSynchronize());
		my_nn->backPropagationGradientDescent(0.001, 2);

	}

	auto stop = high_resolution_clock::now();
	auto duration = duration_cast<milliseconds>(stop - start);
	return duration.count();
}

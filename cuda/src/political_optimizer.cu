#include "political_optimizer.cuh"
#include <cassert>


// Use two blocks (one for party leaders, one for constituency winners)
// Do reduction take also the idx of each point
__global__ void government_formation_idx(float* d_fitness, int* d_party_leaders_idx, int* d_constituency_winners_idx, int n) {
	extern __shared__ volatile float shared_memory[]; // Fitness (n slots) | IDX (n slots)
	assert(n < 32);
	
	if (threadIdx.x < n) { 
		for (int i = 0; i < n; ++i) { // Party leaders
			if (blockIdx.x == 0) {
				shared_memory[threadIdx.x] = d_fitness[i * n + threadIdx.x];
				shared_memory[threadIdx.x + n] = i * n + threadIdx.x;
			}
			else {
				shared_memory[threadIdx.x] = d_fitness[threadIdx.x * n + i];
				shared_memory[threadIdx.x + n] = threadIdx.x * n + i;
			}


			if (threadIdx.x + 32 < n && shared_memory[threadIdx.x] > shared_memory[threadIdx.x + 32]) {
				shared_memory[threadIdx.x] = shared_memory[threadIdx.x + 32];
				shared_memory[threadIdx.x + n] = shared_memory[threadIdx.x + n + 32];
			}


			
			if (threadIdx.x + 16 < n && shared_memory[threadIdx.x] > shared_memory[threadIdx.x + 16]) {
				shared_memory[threadIdx.x] = shared_memory[threadIdx.x + 16];
				shared_memory[threadIdx.x + n] = shared_memory[threadIdx.x + n + 16];
			}
			

			
			if (threadIdx.x + 8 < n && shared_memory[threadIdx.x] > shared_memory[threadIdx.x + 8]) {
				shared_memory[threadIdx.x] = shared_memory[threadIdx.x + 8];
				shared_memory[threadIdx.x + n] = shared_memory[threadIdx.x + n + 8];
			}
			

			
			if (threadIdx.x + 4 < n && shared_memory[threadIdx.x] > shared_memory[threadIdx.x + 4]) {
				shared_memory[threadIdx.x] = shared_memory[threadIdx.x + 4];
				shared_memory[threadIdx.x + n] = shared_memory[threadIdx.x + n + 4];
			}
			

			
			if (threadIdx.x + 2 < n && shared_memory[threadIdx.x] > shared_memory[threadIdx.x + 2]) {
				shared_memory[threadIdx.x] = shared_memory[threadIdx.x + 2];
				shared_memory[threadIdx.x + n] = shared_memory[threadIdx.x + n + 2];
			}
			

			
			if (threadIdx.x + 1 < n && shared_memory[threadIdx.x] > shared_memory[threadIdx.x + 1]) {
				shared_memory[threadIdx.x] = shared_memory[threadIdx.x + 1];
				shared_memory[threadIdx.x + n] = shared_memory[threadIdx.x + n + 1];
			}
			

			if (threadIdx.x == 0) {
				if (blockIdx.x == 0) {
					d_party_leaders_idx[i] = shared_memory[n];
				}
				else {
					d_constituency_winners_idx[i] = shared_memory[n];
				}
			}
		}

	}

}

__global__ void election_campaign(float* d_population, float* d_prev_population, float* d_aux_population, float* d_fitness, float* d_prev_fitness,
	                              int* d_partyleaders_idx, int* d_constwinners_idx, curandState* d_states, int individual_size, int population_size, int n) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;

	if (id < population_size * individual_size) {
		int feature_id = id % individual_size;
		int population_id = id / individual_size;

		int my_party = population_id / n;
		int my_constituency = population_id % n;
		
		

		for (int i = 0; i < 2; ++i) {
			float my_center = (i == 0) ? d_aux_population[d_partyleaders_idx[my_party] * individual_size + feature_id] : d_aux_population[d_constwinners_idx[my_constituency] * individual_size + feature_id];
			float feat = d_population[id];
			float prev_feat = d_prev_population[id];
			float my_fitness = d_fitness[population_id];
			float my_prev_fitness = d_prev_fitness[population_id];
			

			if (my_prev_fitness >= my_fitness) {
				if ((prev_feat <= feat && feat <= my_center) || (prev_feat >= feat && feat >= my_center)) {
					float radius = my_center - feat;
					d_population[id] = my_center + curand_uniform(&d_states[id]) * radius;
				}
				else if ((prev_feat <= my_center && my_center <= feat) || (prev_feat >= my_center && my_center >= feat)) {
					float radius = abs(feat - my_center);
					d_population[id] = my_center + (2 * curand_uniform(&d_states[id]) - 1) * radius;
				}
				else if ((my_center <= prev_feat && prev_feat <= feat) || (my_center >= prev_feat && prev_feat >= feat)) {
					float radius = abs(prev_feat - my_center);
					d_population[id] = my_center + (2 * curand_uniform(&d_states[id]) - 1) * radius;
				}
			}
			else {
				if ((prev_feat <= feat && feat <= my_center) || (prev_feat >= feat && feat >= my_center)) {
					float radius = abs(feat - my_center);
					d_population[id] = my_center + (2 * curand_uniform(&d_states[id]) - 1) * radius;
				}
				else if ((prev_feat <= my_center && my_center <= feat) || (prev_feat >= my_center && my_center >= feat)) {
					float radius = feat - prev_feat;
					d_population[id] = prev_feat + curand_uniform(&d_states[id]) * radius;
				}
				else if ((my_center <= prev_feat && prev_feat <= feat) || (my_center >= prev_feat && prev_feat >= feat)) {
					float radius = abs(my_center - prev_feat);
					d_population[id] = my_center + (2 * curand_uniform(&d_states[id]) - 1) * radius;
				}
			}
		}	
	}
}

__global__ void party_switcher_pop(float* d_population, float* d_fitness, int n, int individual_size, int population_id, int party_to_go, int* min_fitness_idx) {
	

	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < individual_size) {
		// A. Find least fit in the party to go
		float min_fitness = d_fitness[party_to_go * n];
		int min_idx = 0;
		for (int i = 1; i < n; ++i) {
			if (d_fitness[party_to_go * n + i] < min_fitness) {
				min_fitness = d_fitness[party_to_go * n + i];
				min_idx = i;
			}
		}
		float aux = d_population[population_id * individual_size + id];

		d_population[population_id * individual_size + id] = d_population[(party_to_go * n + min_idx) * individual_size + id];
		d_population[(party_to_go * n + min_idx) * individual_size + id] = aux;

		// After party switcher, switch FITNESS
		if (id == 0) {
			min_fitness_idx[0] = party_to_go * n + min_idx;
		}
	}
	
}

__global__ void party_stwicher_fit(float* d_fitness, int origin, int* min_fitness_idx) {
	if (threadIdx.x == 0) {
		float aux = d_fitness[origin];
		d_fitness[origin] = d_fitness[min_fitness_idx[0]];
		d_fitness[min_fitness_idx[0]] = aux;
	}
}

void PoliticalOptimizer::party_switching(float rate, std::mt19937& hgen, std::uniform_real_distribution<float>& dis, std::uniform_int_distribution<int>& dis_int)
{
	for (int i = 0; i < population_size; ++i) {
		if (dis(hgen) < rate) {
			int goto_party = dis_int(hgen);
			goto_party = (i / n + goto_party) % n;

			party_switcher_pop<<<n_blocks_ps, block_size>>>(d_population, d_fitness, n, individual_size, i, goto_party, d_ps_min_fitness_idx);
			party_stwicher_fit<<<1, 32>>>(d_fitness, i, d_ps_min_fitness_idx);
		}
	}
}

__global__ void send_winners_to_parlamentarism(float* d_population, float* d_cloned_population, curandState* d_states, int* to_winner, int* const_winners_idx, int individual_size, int n) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < individual_size * n) {
		int my_constituency = id / individual_size;
		int my_feat = id % individual_size;

		float distance = abs(d_population[const_winners_idx[my_constituency] * individual_size + my_feat] - d_population[const_winners_idx[to_winner[my_constituency]] * individual_size + my_feat]);
		d_cloned_population[my_constituency * individual_size + my_feat] = d_population[const_winners_idx[to_winner[my_constituency]] * individual_size + my_feat] + (2 * curand_uniform(&d_states[id])-1) * distance;
	}
}

__global__ void parlamentarism_update_pop(float* d_population, float* d_cloned_population, float* d_fitness, float* d_cloned_fitness, int* const_winners_idx, int individual_size, int n) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < individual_size * n) {
		int my_constituency = id / individual_size;
		int my_feat = id % individual_size;

		if (d_cloned_fitness[my_constituency] < d_fitness[const_winners_idx[my_constituency]]) {
			d_population[const_winners_idx[my_constituency] * individual_size + my_feat] = d_cloned_population[my_constituency * individual_size + my_feat];
		}
	}
}

__global__ void parlamentarism_update_fitness(float* d_fitness, float* d_cloned_fitness, int* const_winners_idx, int n) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < n) {
		if (d_cloned_fitness[id] < d_fitness[const_winners_idx[id]]) {
			d_fitness[const_winners_idx[id]] = d_cloned_fitness[id];
		}
	}
}

PoliticalOptimizer::PoliticalOptimizer(NN* my_nn, int n, float lambda_start, int base_seed)
{
	start_clock = high_resolution_clock::now();
	this->n = n;
	this->lambda_start = lambda_start;
	this->base_seed = base_seed;
	this->my_nn = my_nn;
	this->my_nn2 = my_nn->clone(n);

	this->d_fitness = my_nn->getFitness();
	this->d_population = my_nn->getTrainableParameters();

	this->d_fitness_clone_leaders = my_nn2->getFitness();
	this->d_population_clone_leaders = my_nn2->getTrainableParameters();
	
	individual_size = my_nn->getOneNNTrainableParameters();
	population_size = my_nn->getNNeuralNetworks();
	assert(my_nn->getNNeuralNetworks() == n * n);

	CUDA_CALL(cudaMalloc(&d_prev_population, individual_size * population_size * sizeof(float) ));
	CUDA_CALL(cudaMalloc(&d_aux_population, individual_size * population_size * sizeof(float)));

	CUDA_CALL(cudaMalloc(&d_prev_fitness, population_size * sizeof(float)));
	CUDA_CALL(cudaMalloc(&d_aux_fitness, population_size * sizeof(float)));

	CUDA_CALL(cudaMalloc(&d_party_leaders_idx, n * sizeof(int)));
	CUDA_CALL(cudaMalloc(&d_constituency_winners_idx, n * sizeof(int)));

	this->n_blocks = (int)ceil((population_size * individual_size * 1.0f) / block_size);
	this->n_blocks_ps = (int)ceil((individual_size * 1.0f) / block_size);

	CUDA_CALL(cudaMalloc(&d_states, individual_size * population_size * sizeof(curandState)));
	CUDA_CALL(cudaMalloc(&d_ps_min_fitness_idx, 1 * sizeof(int)));
	CUDA_CALL(cudaMalloc(&d_parl_to_winners, n * sizeof(int)));

	setup_kernel << <n_blocks, block_size >> > (d_states, population_size * individual_size, base_seed);
}

float PoliticalOptimizer::run(int n_evaluations)
{
	std::random_device rd;
	std::mt19937 hgen(rd());
	hgen.seed(base_seed);
	std::uniform_real_distribution<float> dis(0, 1);
	std::uniform_int_distribution<int>int_dis(1, n - 1);

	int n_evaluations_per_gen = n * n + n;
	int current_evaluations = n*n;
	int n_blocks_parl = (int)ceil((n * individual_size * 1.0f) / block_size);

	cudaDeviceSynchronize();
	my_nn->updateFitness();
	cudaDeviceSynchronize();
	cudaMemcpy(d_prev_population, d_population, individual_size * population_size * sizeof(float), cudaMemcpyDeviceToDevice);
	cudaMemcpy(d_aux_population, d_population, individual_size * population_size * sizeof(float), cudaMemcpyDeviceToDevice);
	cudaMemcpy(d_prev_fitness, d_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice);
	cudaMemcpy(d_aux_fitness, d_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice);
	government_formation_idx << < 2, 32, n * 2 * sizeof(float) >> > (d_fitness, d_party_leaders_idx, d_constituency_winners_idx, n);



	int t = 0;
	std::vector<int> to_winners(n, 0);
	float max_iter = ((n_evaluations - n * n) * 1.0) / (n_evaluations_per_gen * 1.0);
	while (current_evaluations + n_evaluations_per_gen < n_evaluations) {
		current_evaluations += n_evaluations_per_gen;
		
		cudaMemcpy(d_prev_population, d_aux_population, individual_size * population_size * sizeof(float), cudaMemcpyDeviceToDevice);
		cudaMemcpy(d_prev_fitness, d_aux_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice);
		cudaMemcpy(d_aux_population, d_population, individual_size * population_size * sizeof(float), cudaMemcpyDeviceToDevice);
		cudaMemcpy(d_aux_fitness, d_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice);

		election_campaign << <n_blocks, block_size >> > (d_population, d_prev_population, d_aux_population, d_fitness, d_prev_fitness, d_party_leaders_idx,
			d_constituency_winners_idx, d_states, individual_size, population_size, n);
		float rate = (1.0 - t * 1.0 / max_iter) * lambda;
		party_switching(rate, hgen, dis, int_dis);
		keep_bounds << <n_blocks, block_size >> > (d_population, individual_size * population_size);
		cudaDeviceSynchronize();
		my_nn->updateFitness();
		cudaDeviceSynchronize();
		government_formation_idx << < 2, 32, n * 2 * sizeof(float) >> > (d_fitness, d_party_leaders_idx, d_constituency_winners_idx, n);

		
		// Parliamentarism
		for (int i = 0; i < n; ++i) {
			to_winners[i] = (i + int_dis(hgen)) % n;
		}
		
		cudaMemcpy(d_parl_to_winners, to_winners.data(), n * sizeof(int), cudaMemcpyHostToDevice);
		send_winners_to_parlamentarism << <n_blocks_parl, block_size >> > (d_population, d_population_clone_leaders, d_states, d_parl_to_winners, d_constituency_winners_idx, individual_size, n);

		keep_bounds << <n_blocks_parl, block_size >> > (d_population_clone_leaders, individual_size * n);
		cudaDeviceSynchronize();
		my_nn2->updateFitness();
		
		cudaDeviceSynchronize();
		t++;

		
		parlamentarism_update_pop<<<n_blocks_parl, block_size>>>(d_population, d_population_clone_leaders, d_fitness, d_fitness_clone_leaders, d_constituency_winners_idx, individual_size, n);
		parlamentarism_update_fitness<<<1, 32>>>(d_fitness, d_fitness_clone_leaders, d_constituency_winners_idx, n);
		
		cudaDeviceSynchronize();
		
	}
	auto stop = high_resolution_clock::now();
	return duration_cast<milliseconds>(stop - start_clock).count();


}


float PoliticalOptimizer::run_memetic(int n_evaluations, float memetic_perc)
{
	std::random_device rd;
	std::mt19937 hgen(rd());
	hgen.seed(base_seed);
	std::uniform_real_distribution<float> dis(0, 1);
	std::uniform_int_distribution<int>int_dis(1, n - 1);

	int n_evaluations_per_gen = n * n + n + n * 2;
	int current_evaluations = n * n;
	int n_blocks_parl = (int)ceil((n * individual_size * 1.0f) / block_size);

	cudaDeviceSynchronize();
	my_nn->updateFitness();
	cudaDeviceSynchronize();
	cudaMemcpy(d_prev_population, d_population, individual_size * population_size * sizeof(float), cudaMemcpyDeviceToDevice);
	cudaMemcpy(d_aux_population, d_population, individual_size * population_size * sizeof(float), cudaMemcpyDeviceToDevice);
	cudaMemcpy(d_prev_fitness, d_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice);
	cudaMemcpy(d_aux_fitness, d_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice);
	government_formation_idx << < 2, 32, n * 2 * sizeof(float) >> > (d_fitness, d_party_leaders_idx, d_constituency_winners_idx, n);



	int t = 0;
	std::vector<int> to_winners(n, 0);
	float max_iter = ((n_evaluations - n * n) * 1.0) / (n_evaluations_per_gen * 1.0);
	while (current_evaluations + n_evaluations_per_gen < n_evaluations) {
		current_evaluations += n_evaluations_per_gen;

		cudaMemcpy(d_prev_population, d_aux_population, individual_size * population_size * sizeof(float), cudaMemcpyDeviceToDevice);
		cudaMemcpy(d_prev_fitness, d_aux_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice);
		cudaMemcpy(d_aux_population, d_population, individual_size * population_size * sizeof(float), cudaMemcpyDeviceToDevice);
		cudaMemcpy(d_aux_fitness, d_fitness, population_size * sizeof(float), cudaMemcpyDeviceToDevice);

		election_campaign << <n_blocks, block_size >> > (d_population, d_prev_population, d_aux_population, d_fitness, d_prev_fitness, d_party_leaders_idx,
			d_constituency_winners_idx, d_states, individual_size, population_size, n);
		float rate = (1.0 - t * 1.0 / max_iter) * lambda;
		party_switching(rate, hgen, dis, int_dis);
		keep_bounds << <n_blocks, block_size >> > (d_population, individual_size * population_size);
		cudaDeviceSynchronize();
		my_nn->updateFitness();
		cudaDeviceSynchronize();
		government_formation_idx << < 2, 32, n * 2 * sizeof(float) >> > (d_fitness, d_party_leaders_idx, d_constituency_winners_idx, n);


		// Parliamentarism
		for (int i = 0; i < n; ++i) {
			to_winners[i] = (i + int_dis(hgen)) % n;
		}

		cudaMemcpy(d_parl_to_winners, to_winners.data(), n * sizeof(int), cudaMemcpyHostToDevice);
		send_winners_to_parlamentarism << <n_blocks_parl, block_size >> > (d_population, d_population_clone_leaders, d_states, d_parl_to_winners, d_constituency_winners_idx, individual_size, n);

		keep_bounds << <n_blocks_parl, block_size >> > (d_population_clone_leaders, individual_size * n);
		cudaDeviceSynchronize();
		my_nn2->updateFitness();
		my_nn2->backPropagationGradientDescent(0.001, 2); 
		my_nn2->updateFitness();


		cudaDeviceSynchronize();
		t++;


		parlamentarism_update_pop << <n_blocks_parl, block_size >> > (d_population, d_population_clone_leaders, d_fitness, d_fitness_clone_leaders, d_constituency_winners_idx, individual_size, n);
		parlamentarism_update_fitness << <1, 32 >> > (d_fitness, d_fitness_clone_leaders, d_constituency_winners_idx, n);

		cudaDeviceSynchronize();

	}
	auto stop = high_resolution_clock::now();
	return duration_cast<milliseconds>(stop - start_clock).count();


}
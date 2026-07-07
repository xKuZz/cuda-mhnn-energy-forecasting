#pragma once
#include "nn.cuh"
#include "curand_kernel.h"
#include "metaheuristic_commons.cuh"
#include <chrono>
using namespace std::chrono;

class EquilibriumOptimizer
{
private:
	float a1;
	float a2;
	float gp;

	float* d_fitness_expanded;
	float* d_fitness_expanded_sorted;
	int* d_fitness_index;
	int* d_fitness_index_sorted;

	int* d_fitness_index_unique;
	float* d_fitness_unique;

	float* d_r_rand;

	int* d_selected_concentration;
	float* d_concentration_pool;

	float* d_pbest_fitness;
	float* d_pbest;
	bool* d_pbest_mask;
	float* d_population;

	void* d_temp_storage = NULL;
	size_t  temp_storage_bytes = 0;


	int n_neural_networks;
	int one_nn_trainable_parameters;
	const int pool_size = 4;
	int block_size;
	int n_blocks;
	int base_seed;
	NN* my_nn;
	curandState* d_states;
	std::chrono::time_point<std::chrono::high_resolution_clock> start_clock;

public:
	EquilibriumOptimizer(NN* my_nn, float a1 = 2, float a2 = 1, float gp = 0.5, int base_seed = 1996, int block_ize = 1024);
	float run(int n_evaluations);
	float run_memetic(int n_evaluations, float memetic_percent = 0.1);
	
};


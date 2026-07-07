#pragma once
#include "nn.cuh"
#include "curand_kernel.h"
#include <cub/device/device_reduce.cuh>

#include <chrono>
#include <iostream>

using namespace std::chrono;


class WhaleOptimization
{
private:
	float* d_fitness;
	float* d_population;
	float* d_old_population;

	float* d_population_random;

	int* best_individual_pos;
	int individual_size;
	int population_size;
	
	int n_blocks;
	int n_blocks_curand;
	int base_seed;
	cub::KeyValuePair<int, float>* d_best_individual;

	float* d_best_individual_v2;
	float* d_best_fitness;

	void* d_temp_storage = NULL;
	size_t temp_storage_bytes = 0;
	curandState* d_states;
	NN* my_nn;
	int block_size;
	std::chrono::time_point<std::chrono::high_resolution_clock> start_clock;
	 

public:
	WhaleOptimization(NN* my_nn, int base_seed = 1996, int block_size = 1024);
	float run(int n_evaluations);
	float run_memetic(int n_evaluations, float memetic_percent = 0.1);
};



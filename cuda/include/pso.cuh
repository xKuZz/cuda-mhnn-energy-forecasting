#pragma once
#include "nn.cuh"
#include "curand_kernel.h"
#include "metaheuristic_commons.cuh"
#include <chrono>
#include <cub/cub.cuh>
using namespace std::chrono;

class PSO
{

private:
	float* d_fitness;
	float* d_fitness_pbest;
	float* d_population;
	float* d_velocities;
	float* d_pbest;
	cub::KeyValuePair<int, float>* d_gbest;
	curandState* d_states;
	float c1, c2;
	float W;


	void* d_temp_storage = NULL;
	size_t  temp_storage_bytes = 0;

		
	NN* myNN;
	int individual_size;
	int population_size;
	int base_seed;
	int block_size;
	int n_blocks;
	std::chrono::time_point<std::chrono::high_resolution_clock> start_clock;


public:
	PSO(NN* myNN, int base_seed=1996, int block_size=1024, float c1 = 1.5, float c2 = 2.5, float W = 0.6);
	float run(int n_evaluations);
	float run_memetic(int n_evaluations);
};



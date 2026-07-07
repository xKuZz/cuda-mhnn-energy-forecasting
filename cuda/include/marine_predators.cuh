#pragma once

#include "nn.cuh"
#include "curand_kernel.h"
#include "curand.h"
#include <cub/cub.cuh>
#include <chrono>
#include <iostream>
#include <random>

#include "metaheuristic_commons.cuh"
using namespace std::chrono;


class MarinePredators
{
private:
	std::chrono::time_point<std::chrono::high_resolution_clock> start_clock;
	// Hyperparameters
	int population_size;
	int individual_size;
	int block_size;
	int base_seed;

	float FADs;
	float P;

	float Xmin;
	float Xmax;

	// Pointer to the neural network model
	NN* my_nn;

	// Device pointers to relevant data structures for the metaheuristic
	float* d_fitness; // Fitness array;
	float* d_fitness_pbest; // Fitness for pbest (Memory saving)
	float* d_pbest; // Array of best positions for each prey
	float* d_preys; // Array of preys (population) [Neural network trainable parameters]
	bool* d_pbest_mask; // Auxiliary mask to indicate which preys must be updated in the memory saving procedure

	cub::KeyValuePair<int, float>* d_predator; // <Position, Fitness> for best prey (Predator)

	
	// For the FADs permutation
	int* d_keys_permute_in;
	int* d_keys_permute_out;

	float* d_values_permute_in;
	float* d_values_permute_out;
	int num_items_permute;
	int num_segments_permute;
	int* d_permute_offsets;
	


	// Other
	curandGenerator_t gen; // cuRAND generator for host API Calls
	curandState* d_states; // cuRAND states for device API Calls
	void* d_temp_storage = NULL; // CUB Auxiliary Array for Predator Argmin
	size_t temp_storage_bytes = 0; // Size of ^
	void* d_temp_storage_permute = NULL; // CUB Auxiliary Array for FADs permutation
	size_t temp_storage_bytes_permute = 0; // Size of ^
	
	int n_blocks_elementwise_kernels; // Number of blocks for kernels with one thread per feature of the population
	int n_blocks_individualwise_kernels; // Number of blocks for kernels with one thread per individual of the population
public:
	MarinePredators(NN* my_nn, int base_seed = 1996, int block_size = 1024, float FADs = 0.2, float P = 0.5, float Xmin = -1, float Xmax = 1);
	float run(int n_evaluations);
	float run_memetic(int n_evaluations, float memetic_percent = 0.1);
	~MarinePredators() {

	}
};


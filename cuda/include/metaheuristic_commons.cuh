#pragma once

#include "curand_kernel.h"

__global__ void setup_kernel(curandState* states, int size, int seed);


__global__ void memory_saving_fitness_update(float* d_fitness, float* d_fitness_pbest, bool* output_mask, int population_size);
__global__ void memory_saving_features_update(float* d_population, float* d_pbest, bool* mask, int population_size, int individual_size);

__global__ void pbest_population_update(float* d_population, float* d_pbest, float* d_fitness, float* d_pbest_fitness, int population_size, int individual_size);
__global__ void pbest_fitness_update(float* d_fitness, float* d_pbest_fitness, int population_size);

__global__ void keep_bounds(float* d_population, int size, float lower_bound = -1, float upper_bound = 1);
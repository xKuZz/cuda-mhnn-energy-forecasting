#include "metaheuristic_commons.cuh"

__global__ void setup_kernel(curandState* states, int size, int seed) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < size)
		curand_init(seed, id, 0, &states[id]);
}


__global__ void memory_saving_fitness_update(float* d_fitness, float* d_fitness_pbest, bool* output_mask, int population_size) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < population_size) {
		if (d_fitness[id] < d_fitness_pbest[id]) {
			output_mask[id] = true;
			d_fitness_pbest[id] = d_fitness[id];
		}
		else {
			output_mask[id] = false;
			d_fitness[id] = d_fitness_pbest[id];
		}
	}
}

__global__ void memory_saving_features_update(float* d_preys, float* d_pbest, bool* mask, int population_size, int individual_size) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < population_size * individual_size) {
		int my_individual_id = id / individual_size;

		if (mask[my_individual_id] == true)
			d_pbest[id] = d_preys[id];
		else
			d_preys[id] = d_pbest[id];

	}
}

__global__ void pbest_population_update(float* d_population, float* d_pbest, float* d_fitness, float* d_pbest_fitness, int population_size, int individual_size) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;

	if (id < population_size * individual_size) {
		int my_pop_id = id / individual_size;
		if (d_fitness[my_pop_id] < d_pbest_fitness[my_pop_id]) {
			d_pbest[id] = d_population[id];
		}
	}
}


__global__ void pbest_fitness_update(float* d_fitness, float* d_pbest_fitness, int population_size) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;

	if (id < population_size && d_fitness[id] < d_pbest_fitness[id])
		d_pbest_fitness[id] = d_fitness[id];
}

__global__ void keep_bounds(float* d_population, int size, float lower_bound, float upper_bound) {
	int id = threadIdx.x + blockIdx.x * blockDim.x;
	if (id < size) {
		if (d_population[id] < lower_bound)
			d_population[id] = lower_bound;
		else if (d_population[id] > upper_bound)
			d_population[id] = upper_bound;
	}
}
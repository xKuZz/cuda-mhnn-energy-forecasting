CC=g++
SEED ?= 1996
NVCC=nvcc
# Build one executable per seed so repeated experimental runs can be launched
# without overwriting the previous binary name.
CUDAFLAGS=-std=c++17 -arch=sm_89 -D_SERVER_MODE -DSEED=$(SEED)
LIBS=-lcudart -lcurand -lcublas
LIBDIRS=-L/usr/local/cuda-12.0/lib64
INCDIRS=-I/usr/local/cuda-12.0/include -I./$(INC_DIR)
SRC_DIR =src
OBJ_DIR =obj
INC_DIR =include
EXE = main_$(SEED)
OBJS = $(OBJ_DIR)/main.o $(OBJ_DIR)/pso.o $(OBJ_DIR)/dataset.o $(OBJ_DIR)/mlp.o $(OBJ_DIR)/minmaxscaler.o $(OBJ_DIR)/marine_predators.o $(OBJ_DIR)/lstm.o $(OBJ_DIR)/eq_optimizer.o $(OBJ_DIR)/metaheuristic_commons.o $(OBJ_DIR)/nn.o $(OBJ_DIR)/elman.o $(OBJ_DIR)/political_optimizer.o $(OBJ_DIR)/whale_optimization.o

all: bin $(OBJ_DIR) clear bin/$(EXE)

bin:
	mkdir -p bin

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)


bin/$(EXE) : $(OBJS)
	$(NVCC) $(CUDAFLAGS) $(OBJS) -o $@ $(INCDIRS) $(LIBDIRS) $(LIBS)

$(OBJ_DIR)/%.o : $(SRC_DIR)/%.cpp $(INC_DIR)/%.h
	$(NVCC) $(CUDAFLAGS) -c $< -o $@ $(NVCC_LIBS) $(INCDIRS) $(LIBDIRS) $(LIBS)

$(OBJ_DIR)/%.o : $(SRC_DIR)/%.cu
	$(NVCC) $(CUDAFLAGS) -c $< -o $@ $(NVCC_LIBS) $(INCDIRS) $(LIBDIRS) $(LIBS)

$(OBJ_DIR)/%.o : $(SRC_DIR)/%.cu $(INC_DIR)/%.cuh
	$(NVCC) $(CUDAFLAGS) -c $< -o $@ $(NVCC_LIBS) $(INCDIRS) $(LIBDIRS) $(LIBS)

clear: 
	@echo "Clearing object files before building another seed"
	$(RM) $(OBJ_DIR)/*.o
clean:
	@echo "Removing object files and executables"
	$(RM) bin/* $(OBJ_DIR)/*.o
.PHONY: clear clean all

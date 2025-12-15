#!/bin/bash
echo "Compilando para CUDA..."
nvcc -std=c++11 -O3 -arch=sm_70 -o dqn_cuda main.cu

echo "Ejecutando..."
./dqn_cuda
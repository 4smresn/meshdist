#include "crigid.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cfloat>
#include <limits>
#include <vector>

#ifndef USE_CUDA
#error "gpu_distance.cu should only be compiled when USE_CUDA is defined."
#endif

namespace {

struct DeviceAllocation {
	uint2* pairQueueA = nullptr;
	uint2* pairQueueB = nullptr;
	unsigned int* nextCount = nullptr;
	double* bestDist = nullptr;
	unsigned int* pairCount = nullptr;
	id_pair* pairs = nullptr;
	int* overflow = nullptr;

	~DeviceAllocation() {
		if (pairQueueA) cudaFree(pairQueueA);
		if (pairQueueB) cudaFree(pairQueueB);
		if (nextCount) cudaFree(nextCount);
		if (bestDist) cudaFree(bestDist);
		if (pairCount) cudaFree(pairCount);
		if (pairs) cudaFree(pairs);
		if (overflow) cudaFree(overflow);
	}
};

__device__ double atomicMinDouble(double* address, double value) {
	auto addr_as_ull = reinterpret_cast<unsigned long long int*>(address);
	unsigned long long int old = *addr_as_ull, assumed;
	while (value < __longlong_as_double(old)) {
		assumed = old;
		old = atomicCAS(addr_as_ull, assumed, __double_as_longlong(value));
		if (assumed == old) {
			break;
		}
	}
	return __longlong_as_double(old);
}

__device__ double atomicReadDouble(const double* address) {
	auto addr_as_ull = reinterpret_cast<const unsigned long long int*>(address);
	return __longlong_as_double(*addr_as_ull);
}

__device__ void storePair(unsigned int aIdx, unsigned int bIdx,
                          unsigned int maxPairs,
                          unsigned int* pairCount, id_pair* pairs,
                          int* overflow) {
	unsigned int slot = atomicAdd(pairCount, 1u);
	if (slot < maxPairs) {
		pairs[slot] = id_pair(aIdx, bIdx, false);
	} else if (overflow) {
		atomicExch(overflow, 1);
	}
}

__device__ double bboxDistanceSquared(const kmesh::DeviceBVHNode& a,
                                      const kmesh::DeviceBVHNode& b) {
	double dist = 0.0;
	for (int axis = 0; axis < 3; ++axis) {
		double delta = 0.0;
		if (a._max[axis] < b._min[axis]) {
			delta = b._min[axis] - a._max[axis];
		} else if (b._max[axis] < a._min[axis]) {
			delta = a._min[axis] - b._max[axis];
		}
		dist += delta * delta;
	}
	return dist;
}

__global__ void processBVHPairsKernel(
	const kmesh::DeviceBVHNode* nodesA, unsigned int nodeCountA,
	const kmesh::DeviceBVHNode* nodesB, unsigned int nodeCountB,
	const unsigned int* indicesA, const unsigned int* indicesB,
	const vec3f* vertsA, const vec3f* vertsB,
	transf trfA2B,
	const uint2* inputPairs, unsigned int inputCount,
	uint2* outputPairs, unsigned int maxOutput,
	unsigned int* outputCount, int* overflowFlag,
	double* bestDist, unsigned int* bestPairCount,
	unsigned int maxPairs, id_pair* bestPairs) {

	const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= inputCount) {
		return;
	}

	const uint2 pair = inputPairs[idx];
	if (pair.x >= nodeCountA || pair.y >= nodeCountB) {
		return;
	}

	const kmesh::DeviceBVHNode nodeA = nodesA[pair.x];
	const kmesh::DeviceBVHNode nodeB = nodesB[pair.y];

	const double bound = bboxDistanceSquared(nodeA, nodeB);
	if (bound > atomicReadDouble(bestDist)) {
		return;
	}

	const bool leafA = nodeA.left < 0;
	const bool leafB = nodeB.left < 0;

	if (leafA && leafB) {
		for (unsigned int i = 0; i < nodeA.count; ++i) {
			const vec3f aTransformed = trfA2B.getVertex(vertsA[indicesA[nodeA.start + i]]);
			for (unsigned int j = 0; j < nodeB.count; ++j) {
				const vec3f bPoint = vertsB[indicesB[nodeB.start + j]];
				const double dist = (aTransformed - bPoint).squareLength();
				const double prevBest = atomicMinDouble(bestDist, dist);
				if (dist < prevBest) {
					atomicExch(bestPairCount, 0u);
					storePair(indicesA[nodeA.start + i], indicesB[nodeB.start + j],
					          maxPairs, bestPairCount, bestPairs, overflowFlag);
				} else {
					const double bestValue = atomicReadDouble(bestDist);
					const double scale = bestValue == 0.0 ? 1.0 : fabs(bestValue);
					if (fabs(dist - bestValue) <= 1e-12 * scale) {
						storePair(indicesA[nodeA.start + i], indicesB[nodeB.start + j],
						          maxPairs, bestPairCount, bestPairs, overflowFlag);
					}
				}
			}
		}
		return;
	}

	const auto pushChild = [&](int childA, int childB) {
		if (childA < 0 || childB < 0) {
			return;
		}
		const double childBound = bboxDistanceSquared(nodesA[childA], nodesB[childB]);
		if (childBound > atomicReadDouble(bestDist)) {
			return;
		}
		const unsigned int slot = atomicAdd(outputCount, 1u);
		if (slot < maxOutput) {
			outputPairs[slot] = make_uint2(childA, childB);
		} else if (overflowFlag) {
			atomicExch(overflowFlag, 1);
		}
	};

	if (leafA) {
		pushChild(pair.x, nodeB.left);
		pushChild(pair.x, nodeB.right);
	} else if (leafB) {
		pushChild(nodeA.left, pair.y);
		pushChild(nodeA.right, pair.y);
	} else {
		pushChild(nodeA.left, nodeB.left);
		pushChild(nodeA.left, nodeB.right);
		pushChild(nodeA.right, nodeB.left);
		pushChild(nodeA.right, nodeB.right);
	}
}

} // namespace

REAL kmesh::distNaiveGPU(const kmesh* other, const transf& trf, std::vector<id_pair>& rets)
{
	rets.clear();
	if (_num_vtx == 0 || other->_num_vtx == 0) {
		return std::numeric_limits<REAL>::max();
	}

	const size_t totalPairs =
		static_cast<size_t>(_num_vtx) * static_cast<size_t>(other->_num_vtx);
	const size_t pairCapacity = std::max<size_t>(1,
		std::min<size_t>(MAX_PAIR_NUM, totalPairs));

	vec3f* deviceVertsA = getDeviceVertices();
	vec3f* deviceVertsB = other->getDeviceVertices();
	const DeviceBVH& devBVHA = getDeviceBVH();
	const DeviceBVH& devBVHB = other->getDeviceBVH();
	if (deviceVertsA == nullptr || deviceVertsB == nullptr ||
		devBVHA.nodes == nullptr || devBVHB.nodes == nullptr ||
		devBVHA.indices == nullptr || devBVHB.indices == nullptr) {
		return distBVH(other, trf, rets);
	}

	const size_t queueCapacity = std::max<size_t>(devBVHA.nodeCount, devBVHB.nodeCount) * 8 + 8;
	if (queueCapacity == 0) {
		return distBVH(other, trf, rets);
	}

	DeviceAllocation buffers;
	cudaStream_t stream = nullptr;

#define CUDA_CHECK_OR_FALLBACK(call)                                                     \
	do {                                                                                 \
		const cudaError_t err = (call);                                                  \
		if (err != cudaSuccess) {                                                        \
			fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__,              \
			        cudaGetErrorString(err));                                            \
			if (stream) cudaStreamDestroy(stream);                                       \
			return distBVH(other, trf, rets);                                            \
		}                                                                                \
	} while (0)

	CUDA_CHECK_OR_FALLBACK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
	CUDA_CHECK_OR_FALLBACK(cudaMalloc(reinterpret_cast<void**>(&buffers.pairQueueA), queueCapacity * sizeof(uint2)));
	CUDA_CHECK_OR_FALLBACK(cudaMalloc(reinterpret_cast<void**>(&buffers.pairQueueB), queueCapacity * sizeof(uint2)));
	CUDA_CHECK_OR_FALLBACK(cudaMalloc(reinterpret_cast<void**>(&buffers.nextCount), sizeof(unsigned int)));
	CUDA_CHECK_OR_FALLBACK(cudaMalloc(reinterpret_cast<void**>(&buffers.bestDist), sizeof(double)));
	CUDA_CHECK_OR_FALLBACK(cudaMalloc(reinterpret_cast<void**>(&buffers.pairCount), sizeof(unsigned int)));
	CUDA_CHECK_OR_FALLBACK(cudaMalloc(reinterpret_cast<void**>(&buffers.pairs), pairCapacity * sizeof(id_pair)));
	CUDA_CHECK_OR_FALLBACK(cudaMalloc(reinterpret_cast<void**>(&buffers.overflow), sizeof(int)));

	const double initBest = std::numeric_limits<double>::max();
	CUDA_CHECK_OR_FALLBACK(cudaMemcpyAsync(buffers.bestDist, &initBest, sizeof(double), cudaMemcpyHostToDevice, stream));
	CUDA_CHECK_OR_FALLBACK(cudaMemsetAsync(buffers.pairCount, 0, sizeof(unsigned int), stream));
	CUDA_CHECK_OR_FALLBACK(cudaMemsetAsync(buffers.overflow, 0, sizeof(int), stream));
	CUDA_CHECK_OR_FALLBACK(cudaStreamSynchronize(stream));

	std::vector<uint2> currentPairs(1);
	currentPairs[0] = make_uint2(0u, 0u);
	std::vector<uint2> nextPairs;

	while (!currentPairs.empty()) {
		if (currentPairs.size() > queueCapacity) {
			cudaStreamDestroy(stream);
			return distBVH(other, trf, rets);
		}

		CUDA_CHECK_OR_FALLBACK(cudaMemcpyAsync(buffers.pairQueueA, currentPairs.data(),
		                                       currentPairs.size() * sizeof(uint2),
		                                       cudaMemcpyHostToDevice, stream));
		CUDA_CHECK_OR_FALLBACK(cudaMemsetAsync(buffers.nextCount, 0, sizeof(unsigned int), stream));
		CUDA_CHECK_OR_FALLBACK(cudaMemsetAsync(buffers.overflow, 0, sizeof(int), stream));

		const unsigned int workItems = static_cast<unsigned int>(currentPairs.size());
		const dim3 block(256);
		const dim3 grid((workItems + block.x - 1) / block.x);
		processBVHPairsKernel<<<grid, block, 0, stream>>>(
			devBVHA.nodes, devBVHA.nodeCount,
			devBVHB.nodes, devBVHB.nodeCount,
			devBVHA.indices, devBVHB.indices,
			deviceVertsA, deviceVertsB,
			trf,
			buffers.pairQueueA, workItems,
			buffers.pairQueueB, static_cast<unsigned int>(queueCapacity),
			buffers.nextCount, buffers.overflow,
			buffers.bestDist, buffers.pairCount,
			static_cast<unsigned int>(pairCapacity), buffers.pairs);
		CUDA_CHECK_OR_FALLBACK(cudaGetLastError());
		CUDA_CHECK_OR_FALLBACK(cudaStreamSynchronize(stream));

		int overflowHost = 0;
		unsigned int nextCountHost = 0;
		CUDA_CHECK_OR_FALLBACK(cudaMemcpy(&overflowHost, buffers.overflow, sizeof(int), cudaMemcpyDeviceToHost));
		if (overflowHost) {
			cudaStreamDestroy(stream);
			return distBVH(other, trf, rets);
		}
		CUDA_CHECK_OR_FALLBACK(cudaMemcpy(&nextCountHost, buffers.nextCount, sizeof(unsigned int), cudaMemcpyDeviceToHost));

		nextPairs.resize(nextCountHost);
		if (nextCountHost > 0) {
			CUDA_CHECK_OR_FALLBACK(cudaMemcpy(nextPairs.data(), buffers.pairQueueB,
			                                  nextCountHost * sizeof(uint2), cudaMemcpyDeviceToHost));
		}

		currentPairs.swap(nextPairs);
		nextPairs.clear();
		std::swap(buffers.pairQueueA, buffers.pairQueueB);
	}

	double bestDistHost = initBest;
	unsigned int pairCountHost = 0;
	CUDA_CHECK_OR_FALLBACK(cudaMemcpy(&bestDistHost, buffers.bestDist, sizeof(double), cudaMemcpyDeviceToHost));
	CUDA_CHECK_OR_FALLBACK(cudaMemcpy(&pairCountHost, buffers.pairCount, sizeof(unsigned int), cudaMemcpyDeviceToHost));

	if (bestDistHost == initBest) {
		if (stream) {
			cudaStreamDestroy(stream);
		}
		return distBVH(other, trf, rets);
	}

	const unsigned int validPairs = std::min(pairCountHost, static_cast<unsigned int>(pairCapacity));
	rets.resize(validPairs);
	if (validPairs > 0) {
		CUDA_CHECK_OR_FALLBACK(cudaMemcpy(rets.data(), buffers.pairs,
		                                  sizeof(id_pair) * validPairs,
		                                  cudaMemcpyDeviceToHost));
	}

	if (stream) {
		cudaStreamDestroy(stream);
	}

#undef CUDA_CHECK_OR_FALLBACK
	return static_cast<REAL>(bestDistHost);
}

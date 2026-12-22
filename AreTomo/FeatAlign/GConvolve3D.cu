#include "CFeatAlignInc.h"
#include <math.h>

using namespace McAreTomo::AreTomo::FeatAlign;

static __global__ void mGConvolve
(	float* gfIn,
	float* gfOut,
	float* gfWeights,
	int iSizeX,
	int iRadius,
	int iAxis
)
{	int x = blockIdx.x * blockDim.x + threadIdx.x;
	if(x >= iSizeX) return;
	//---------------------------
	int aiPos[] = {x, (int)blockIdx.y, (int)blockIdx.z};
	int aiSize[] = {iSizeX, (int)gridDim.y, (int)gridDim.z};
	size_t atStep[] = {1, (size_t)iSizeX, (size_t)iSizeX * gridDim.y};
	size_t tVoxel = aiPos[2] * atStep[2] + aiPos[1] * atStep[1] + x;
	//---------------------------
	int iPos = aiPos[iAxis];
	int iStart = max(-iRadius, -iPos);
	int iEnd = min(iRadius, aiSize[iAxis] - 1 - iPos);
	size_t tStep = atStep[iAxis];
	float* gfSrc = gfIn + (tVoxel - iPos * tStep);
	//---------------------------
	float fSum = 0.0f, fSumW = 0.0f;
	for(int i=iStart; i<=iEnd; i++)
	{	float fW = gfWeights[i + iRadius];
		float fVal = gfSrc[(iPos + i) * tStep];
		fSum += (fVal * fW);
		fSumW += fW;
	}
	gfOut[tVoxel] = fSum / fSumW;
}

GConvolve3D::GConvolve3D(void)
{
	m_gfWeights = 0L;
	m_iRadius = 0;
}

GConvolve3D::~GConvolve3D(void)
{
	this->Clean();
}

void GConvolve3D::Clean(void)
{
	if(m_gfWeights != 0L) cudaFree(m_gfWeights);
	m_gfWeights = 0L;
}

void GConvolve3D::SetSize(int* piVolSize)
{
	for(int i=0; i<3; i++) m_aiVolSize[i] = piVolSize[i];
}

void GConvolve3D::SetGaussian(float fSigma)
{
	int iRadius = (int)ceilf(fSigma * 3.0f);
	if(iRadius < 1) iRadius = 1;
	int iSize = iRadius * 2 + 1;
	float* pfWeights = new float[iSize];
	for(int i=0; i<iSize; i++)
	{	float fR = (i - iRadius) / fSigma;
		pfWeights[i] = expf(-0.5f * fR * fR);
	}
	mSetWeights(pfWeights, iRadius);
	delete[] pfWeights;
}

void GConvolve3D::mSetWeights(float* pfWeights, int iRadius)
{
	this->Clean();
	m_iRadius = iRadius;
	size_t tBytes = sizeof(float) * (iRadius * 2 + 1);
	cudaMalloc(&m_gfWeights, tBytes);
	cudaMemcpy(m_gfWeights, pfWeights, tBytes, cudaMemcpyDefault);
}

void GConvolve3D::DoIt
(	float* gfIn, 
	float* gfOut, 
	int iAxis
)
{	dim3 aBlockDim(128, 1, 1);
	dim3 aGridDim((m_aiVolSize[0] + aBlockDim.x - 1) / aBlockDim.x,
	   m_aiVolSize[1], m_aiVolSize[2]);
	mGConvolve<<<aGridDim, aBlockDim>>>(gfIn, gfOut, m_gfWeights,
	   m_aiVolSize[0], m_iRadius, iAxis);
	cudaDeviceSynchronize();
}

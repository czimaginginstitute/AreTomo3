#include "CFeatAlignInc.h"

using namespace McAreTomo::AreTomo::FeatAlign;

//--------------------------------------------------------------------
// The amplitude of a Gaussian low-pass filter falls to 0.5 at the
// period of 2 * pi * sigma / sqrt(2 * ln(2)) = 5.336 * sigma
//--------------------------------------------------------------------
static float s_fPeriodToSigma = 1.0f / 5.336f;

static __global__ void mGSubtract(float* gfVol, float* gfSub, int iSizeX)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	if(x >= iSizeX) return;
	size_t i = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * iSizeX + x;
	gfVol[i] -= gfSub[i];
}

GBandPass3D::GBandPass3D(void)
{
}

GBandPass3D::~GBandPass3D(void)
{
}

void GBandPass3D::DoIt
(	float* gfVol, 
	float* gfBuf, 
	int* piVolSize,
	float fMinPeriod, 
	float fMaxPeriod,
	float* gfOut
)
{	GConvolve3D aGConvolve;
	aGConvolve.SetSize(piVolSize);
	//-----------------
	aGConvolve.SetGaussian(fMinPeriod * s_fPeriodToSigma);
	aGConvolve.DoIt(gfVol, gfOut, 0);
	aGConvolve.DoIt(gfOut, gfBuf, 1);
	aGConvolve.DoIt(gfBuf, gfOut, 2);
	//-----------------
	aGConvolve.SetGaussian(fMaxPeriod * s_fPeriodToSigma);
	aGConvolve.DoIt(gfVol, gfBuf, 0);
	aGConvolve.DoIt(gfBuf, gfVol, 1);
	aGConvolve.DoIt(gfVol, gfBuf, 2);
	//-----------------
	dim3 aBlockDim(128, 1, 1);
	dim3 aGridDim((piVolSize[0] + aBlockDim.x - 1) / aBlockDim.x,
	   piVolSize[1], piVolSize[2]);
	mGSubtract<<<aGridDim, aBlockDim>>>(gfOut, gfBuf, piVolSize[0]);
	cudaDeviceSynchronize();
}

#include "CFeatAlignInc.h"

using namespace McAreTomo::AreTomo::FeatAlign;

//--------------------------------------------------------------------
// Product of two in-plane slopes. iProd: 0 for Gx * Gx, 1 for 
// Gy * Gy, 2 for Gx * Gy. Slopes are central differences, one-sided 
// at the volume borders.
//--------------------------------------------------------------------
static __global__ void mGSlopeProduct
(	float* gfVol,
	float* gfOut,
	int iSizeX,
	int iProd
)
{	int x = blockIdx.x * blockDim.x + threadIdx.x;
	if(x >= iSizeX) return;
	int y = blockIdx.y, iSizeY = gridDim.y;
	size_t tSec = (size_t)blockIdx.z * iSizeY * iSizeX;
	float* gfSec = gfVol + tSec;
	//---------------------------
	float fGx = 0.0f, fGy = 0.0f;
	if(iProd != 1)
	{	int x0 = max(x - 1, 0), x1 = min(x + 1, iSizeX - 1);
		fGx = (gfSec[y * iSizeX + x1] - gfSec[y * iSizeX + x0])
		   / max(x1 - x0, 1);
	}
	if(iProd != 0)
	{	int y0 = max(y - 1, 0), y1 = min(y + 1, iSizeY - 1);
		fGy = (gfSec[y1 * iSizeX + x] - gfSec[y0 * iSizeX + x])
		   / max(y1 - y0, 1);
	}
	//---------------------------
	float fProd = fGx * fGy;
	if(iProd == 0) fProd = fGx * fGx;
	else if(iProd == 1) fProd = fGy * fGy;
	gfOut[tSec + y * iSizeX + x] = fProd;
}

//--------------------------------------------------------------------
// Eigenvalues of [[Gxx, Gxy], [Gxy, Gyy]].
//--------------------------------------------------------------------
static __global__ void mGEigenvalues
(	float* gfXX,
	float* gfYY,
	float* gfXY,
	float* gfMinEigen,
	float* gfIsotropy,
	int iSizeX
)
{	int x = blockIdx.x * blockDim.x + threadIdx.x;
	if(x >= iSizeX) return;
	size_t i = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * iSizeX + x;
	//---------------------------
	float fMean = 0.5f * (gfXX[i] + gfYY[i]);
	float fHalf = 0.5f * (gfXX[i] - gfYY[i]);
	float fDiff = sqrtf(fHalf * fHalf + gfXY[i] * gfXY[i]);
	float fMin = fmaxf(fMean - fDiff, 0.0f);
	float fMax = fMean + fDiff;
	gfMinEigen[i] = fMin;
	gfIsotropy[i] = (fMax > 0.0f) ? fMin / fMax : 0.0f;
}

static __global__ void mGKeepDark(float* gfVol, int iSizeX)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	if(x >= iSizeX) return;
	size_t i = ((size_t)blockIdx.z * gridDim.y + blockIdx.y) * iSizeX + x;
	gfVol[i] = fminf(gfVol[i], 0.0f);
}

GKeepDark3D::GKeepDark3D(void)
{
}

GKeepDark3D::~GKeepDark3D(void)
{
}

void GKeepDark3D::DoIt(float* gfVol, int* piVolSize)
{
	dim3 aBlockDim(128, 1, 1);
	dim3 aGridDim((piVolSize[0] + aBlockDim.x - 1) / aBlockDim.x,
	   piVolSize[1], piVolSize[2]);
	mGKeepDark<<<aGridDim, aBlockDim>>>(gfVol, piVolSize[0]);
	cudaDeviceSynchronize();
}

GStructScore3D::GStructScore3D(void)
{
}

GStructScore3D::~GStructScore3D(void)
{
}

void GStructScore3D::DoIt
(	float* gfVol, 
	float* gfBuf, 
	float** ppfProds,
	int* piVolSize,
	float* pfSigmas
)
{	dim3 aBlockDim(128, 1, 1);
	dim3 aGridDim((piVolSize[0] + aBlockDim.x - 1) / aBlockDim.x,
	   piVolSize[1], piVolSize[2]);
	GConvolve3D aGConvolve;
	aGConvolve.SetSize(piVolSize);
	//-----------------------------------------------
	// Gaussian weighted averages of slope products
	//-----------------------------------------------
	for(int i=0; i<3; i++)
	{	float* gfProd = ppfProds[i];
		mGSlopeProduct<<<aGridDim, aBlockDim>>>(gfVol, gfBuf,
		   piVolSize[0], i);
		aGConvolve.SetGaussian(pfSigmas[0]);
		aGConvolve.DoIt(gfBuf, gfProd, 0);
		aGConvolve.SetGaussian(pfSigmas[1]);
		aGConvolve.DoIt(gfProd, gfBuf, 1);
		aGConvolve.SetGaussian(pfSigmas[2]);
		aGConvolve.DoIt(gfBuf, gfProd, 2);
	}
	//-----------------
	mGEigenvalues<<<aGridDim, aBlockDim>>>(ppfProds[0], ppfProds[1],
	   ppfProds[2], gfVol, gfBuf, piVolSize[0]);
	cudaDeviceSynchronize();
}

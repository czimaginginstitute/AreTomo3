#include "CFeatAlignInc.h"
#include <memory.h>
#include <math.h>

using namespace McAreTomo::AreTomo::FeatAlign;

static float s_fD2R = 0.01745329f;

//--------------------------------------------------------------------
// Bilinear interpolation. Zero is returned outside the image.
//--------------------------------------------------------------------
static __device__ float mGInterpolate
(	float* gfImg,
	int iSizeX,
	int iSizeY,
	float fX,
	float fY
)
{	int x = (int)floorf(fX), y = (int)floorf(fY);
	if(x < 0 || x >= iSizeX - 1) return 0.0f;
	if(y < 0 || y >= iSizeY - 1) return 0.0f;
	fX -= x; fY -= y;
	float* gfPix = gfImg + y * iSizeX + x;
	return (gfPix[0] * (1 - fX) + gfPix[1] * fX) * (1 - fY)
	   + (gfPix[iSizeX] * (1 - fX) + gfPix[iSizeX + 1] * fX) * fY;
}

//--------------------------------------------------------------------
// Add the back-projection of one tilt image, scaled by fWeight, to
// the boxes of all targets. gfTargets has x, y, z of each target.
//--------------------------------------------------------------------
static __global__ void mGAddProj
(	float* gfImg,
	int iSizeX,
	int iSizeY,
	float* gfTargets,
	int iNumTargets,
	int iHalf,
	int iStep,
	float4 aProj, // cos, sin, shift x, shift y
	float fWeight,
	float* gfBoxes
)
{	int iWin = 2 * iHalf + 1;
	int iVoxels = iWin * iWin * iWin;
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if(i >= iVoxels || (int)blockIdx.y >= iNumTargets) return;
	//---------------------------
	float* gfT = gfTargets + 3 * blockIdx.y;
	float fX = gfT[0] + (i / (iWin * iWin) - iHalf) * iStep;
	float fZ = gfT[2] + ((i / iWin) % iWin - iHalf) * iStep;
	float fV = gfT[1] + (i % iWin - iHalf) * iStep + aProj.w;
	//-----------------------------------------------
	// Same projection geometry as in GBackProj
	//-----------------------------------------------
	float fU = fX * aProj.x + fZ * aProj.y + aProj.z;
	fU += (iSizeX / 2);
	fV += (iSizeY / 2);
	gfBoxes[(size_t)blockIdx.y * iVoxels + i] += (fWeight
	   * mGInterpolate(gfImg, iSizeX, iSizeY, fU, fV));
}

//--------------------------------------------------------------------
// Standard deviation in each box after the back-projection of the
// image is added. Each thread calculates one target at one candidate
// of tilt angle and shift.
//--------------------------------------------------------------------
static __global__ void mGScan
(	float* gfImg,
	int iSizeX,
	int iSizeY,
	float* gfTargets,
	int iNumTargets,
	int iHalf,
	int iStep,
	float4* gCands,
	float fBoxWeight,
	float fImgWeight,
	float* gfBoxes,
	float* gfSigmas
)
{	int t = blockIdx.x * blockDim.x + threadIdx.x;
	if(t >= iNumTargets) return;
	float4 aProj = gCands[blockIdx.y];
	int iWin = 2 * iHalf + 1;
	int iVoxels = iWin * iWin * iWin;
	float* gfT = gfTargets + 3 * t;
	float* gfBox = gfBoxes + (size_t)t * iVoxels;
	//---------------------------
	float fV0 = gfT[1] - iHalf * iStep + aProj.w + iSizeY / 2;
	float fU0 = aProj.z + iSizeX / 2;
	float fSum = 0.0f, fSum2 = 0.0f;
	for(int x=0; x<iWin; x++)
	{	float fUx = fU0 + (gfT[0] + (x - iHalf) * iStep) 
		   * aProj.x;
		for(int z=0; z<iWin; z++)
		{	float fU = fUx + (gfT[2] + (z - iHalf) * iStep) 
			   * aProj.y;
			float fS = 0.0f, fS2 = 0.0f;
			for(int y=0; y<iWin; y++)
			{	float fVal = fImgWeight * mGInterpolate(gfImg, 
				   iSizeX, iSizeY, fU, fV0 + y * iStep);
				fVal += (fBoxWeight 
				   * gfBox[(x * iWin + z) * iWin + y]);
				fS += fVal;
				fS2 += (fVal * fVal);
			}
			fSum += fS;
			fSum2 += fS2;
		}
	}
	fSum /= iVoxels;
	float fVar = fSum2 / iVoxels - fSum * fSum;
	gfSigmas[blockIdx.y * iNumTargets + t] = sqrtf(fmaxf(fVar, 0.0f));
}

//--------------------------------------------------------------------
// Band-pass filter and ramp filter along x, which is perpendicular
// to the tilt axis.
//--------------------------------------------------------------------
static __global__ void mGFilter
(	cufftComplex* gCmp,
	int iCmpX,
	int iFFTx,
	float fSigma1, // pixel, low-pass
	float fSigma2  // pixel, high-pass
)
{	int x = blockIdx.x * blockDim.x + threadIdx.x;
	if(x >= iCmpX) return;
	int y = blockIdx.y, iSizeY = gridDim.y;
	float fKx = x / (float)iFFTx;
	float fKy = ((y > iSizeY / 2) ? y - iSizeY : y) / (float)iSizeY;
	float fK2 = -19.7392088f * (fKx * fKx + fKy * fKy);
	float fFilt = expf(fK2 * fSigma1 * fSigma1)
	   - expf(fK2 * fSigma2 * fSigma2);
	fFilt *= fKx;
	gCmp[y * iCmpX + x].x *= fFilt;
	gCmp[y * iCmpX + x].y *= fFilt;
}

GTargetSigma::GTargetSigma(void)
{
	m_gfImgs = 0L;
	m_gfTargets = 0L;
	m_gfBoxes = 0L;
	m_gCands = 0L;
	m_gfSigmas = 0L;
	m_iMaxCands = 0;
}

GTargetSigma::~GTargetSigma(void)
{
	this->Clean();
}

void GTargetSigma::Clean(void)
{
	if(m_gfImgs != 0L) cudaFree(m_gfImgs);
	if(m_gfTargets != 0L) cudaFree(m_gfTargets);
	if(m_gfBoxes != 0L) cudaFree(m_gfBoxes);
	if(m_gCands != 0L) cudaFree(m_gCands);
	if(m_gfSigmas != 0L) cudaFree(m_gfSigmas);
	m_gfImgs = 0L;
	m_gfTargets = 0L;
	m_gfBoxes = 0L;
	m_gCands = 0L;
	m_gfSigmas = 0L;
}

bool GTargetSigma::Setup
(	int* piStkSize, 
	float* pfTargets, 
	int iNumTargets,
	int iHalf, 
	int iStep, 
	int iMaxCands
)
{	this->Clean();
	memcpy(m_aiStkSize, piStkSize, sizeof(m_aiStkSize));
	m_iNumTargets = iNumTargets;
	m_iHalf = iHalf;
	m_iStep = iStep;
	m_iMaxCands = iMaxCands;
	int iWin = 2 * m_iHalf + 1;
	m_iVoxels = iWin * iWin * iWin;
	//-----------------
	size_t tImgs = sizeof(float) * piStkSize[0] * piStkSize[1];
	tImgs *= piStkSize[2];
	size_t tBoxes = sizeof(float) * m_iVoxels * m_iNumTargets;
	size_t tTargets = sizeof(float) * 3 * m_iNumTargets;
	size_t tSigmas = sizeof(float) * m_iNumTargets * m_iMaxCands;
	bool bOk = cudaMalloc(&m_gfImgs, tImgs) == cudaSuccess;
	bOk = bOk && cudaMalloc(&m_gfBoxes, tBoxes) == cudaSuccess;
	bOk = bOk && cudaMalloc(&m_gfTargets, tTargets) == cudaSuccess;
	bOk = bOk && cudaMalloc(&m_gfSigmas, tSigmas) == cudaSuccess;
	bOk = bOk && cudaMalloc(&m_gCands, sizeof(float4) * m_iMaxCands)
	   == cudaSuccess;
	if(!bOk)
	{	this->Clean();
		return false;
	}
	cudaMemcpy(m_gfTargets, pfTargets, tTargets, cudaMemcpyDefault);
	return true;
}

//--------------------------------------------------------------------
// 1. Outliers beyond 5 std are clipped.
// 2. The filtered image is scaled to unit std in its central area.
//--------------------------------------------------------------------
void GTargetSigma::SetImage
(	int iTilt, 
	float* pfImg, 
	float fMinPeriod, 
	float fMaxPeriod
)
{	int iSizeX = m_aiStkSize[0], iSizeY = m_aiStkSize[1];
	int iPixels = iSizeX * iSizeY;
	double dSum = 0.0, dSum2 = 0.0;
	for(int i=0; i<iPixels; i++)
	{	dSum += pfImg[i];
		dSum2 += (double)pfImg[i] * pfImg[i];
	}
	dSum /= iPixels;
	float fMean = (float)dSum;
	float fStd = (float)sqrt(fmax(dSum2 / iPixels - dSum * dSum, 0.0));
	if(fStd <= 0) fStd = 1.0f;
	//-----------------
	int aiPadSize[] = {(iSizeX / 2 + 1) * 2, iSizeY};
	size_t tPadBytes = sizeof(float) * aiPadSize[0] * aiPadSize[1];
	float* pfPad = new float[aiPadSize[0] * aiPadSize[1]];
	memset(pfPad, 0, tPadBytes);
	for(int y=0; y<iSizeY; y++)
	{	for(int x=0; x<iSizeX; x++)
		{	float fVal = (pfImg[y * iSizeX + x] - fMean) / fStd;
			pfPad[y * aiPadSize[0] + x] = 
			   fminf(fmaxf(fVal, -5.0f), 5.0f);
		}
	}
	float* gfPad = 0L;
	cudaMalloc(&gfPad, tPadBytes);
	cudaMemcpy(gfPad, pfPad, tPadBytes, cudaMemcpyDefault);
	//-----------------------------------------------
	// See GBandPass3D for the factor of 5.336
	//-----------------------------------------------
	int aiCmpSize[] = {aiPadSize[0] / 2, iSizeY};
	m_aForwardFFT.CreateForwardPlan(aiPadSize, true);
	m_aInverseFFT.CreateInversePlan(aiCmpSize, true);
	m_aForwardFFT.Forward(gfPad, true);
	dim3 aBlockDim(128, 1, 1);
	dim3 aGridDim((aiCmpSize[0] + aBlockDim.x - 1) / aBlockDim.x,
	   iSizeY, 1);
	mGFilter<<<aGridDim, aBlockDim>>>((cufftComplex*)gfPad,
	   aiCmpSize[0], iSizeX, fMinPeriod / 5.336f, fMaxPeriod / 5.336f);
	m_aInverseFFT.Inverse((cufftComplex*)gfPad);
	cudaMemcpy(pfPad, gfPad, tPadBytes, cudaMemcpyDefault);
	cudaFree(gfPad);
	//-----------------
	int iX0 = iSizeX / 10, iY0 = iSizeY / 10, iCount = 0;
	dSum = 0.0; dSum2 = 0.0;
	for(int y=iY0; y<iSizeY-iY0; y++)
	{	for(int x=iX0; x<iSizeX-iX0; x++)
		{	float fVal = pfPad[y * aiPadSize[0] + x];
			dSum += fVal;
			dSum2 += (double)fVal * fVal;
			iCount += 1;
		}
	}
	dSum /= iCount;
	fStd = (float)sqrt(fmax(dSum2 / iCount - dSum * dSum, 0.0));
	if(fStd <= 0) fStd = 1.0f;
	//-----------------
	float* pfOut = new float[iPixels];
	for(int y=0; y<iSizeY; y++)
	{	for(int x=0; x<iSizeX; x++)
		{	pfOut[y * iSizeX + x] = 
			   pfPad[y * aiPadSize[0] + x] / fStd;
		}
	}
	cudaMemcpy(m_gfImgs + (size_t)iTilt * iPixels, pfOut, 
	   sizeof(float) * iPixels, cudaMemcpyDefault);
	delete[] pfPad;
	delete[] pfOut;
}

void GTargetSigma::ClearBoxes(void)
{
	cudaMemset(m_gfBoxes, 0, 
	   sizeof(float) * m_iVoxels * m_iNumTargets);
}

void GTargetSigma::AddProj
(	int iTilt, 
	float fTilt, 
	float* pfShift, 
	float fWeight
)
{	float4 aProj = make_float4(cosf(fTilt * s_fD2R), 
	   sinf(fTilt * s_fD2R), pfShift[0], pfShift[1]);
	size_t tPixels = (size_t)m_aiStkSize[0] * m_aiStkSize[1];
	dim3 aBlockDim(256, 1, 1);
	dim3 aGridDim((m_iVoxels + aBlockDim.x - 1) / aBlockDim.x,
	   m_iNumTargets, 1);
	mGAddProj<<<aGridDim, aBlockDim>>>(m_gfImgs + iTilt * tPixels,
	   m_aiStkSize[0], m_aiStkSize[1], m_gfTargets, m_iNumTargets,
	   m_iHalf, m_iStep, aProj, fWeight, m_gfBoxes);
	cudaDeviceSynchronize();
}

void GTargetSigma::Scan
(	int iTilt, 
	float* pfCands, 
	int iNumCands,
	float fBoxWeight, 
	float fImgWeight, 
	float* pfSigmas
)
{	float4* pCands = new float4[iNumCands];
	for(int i=0; i<iNumCands; i++)
	{	float* pfC = pfCands + 3 * i;
		pCands[i] = make_float4(cosf(pfC[0] * s_fD2R), 
		   sinf(pfC[0] * s_fD2R), pfC[1], pfC[2]);
	}
	cudaMemcpy(m_gCands, pCands, sizeof(float4) * iNumCands, 
	   cudaMemcpyDefault);
	delete[] pCands;
	//-----------------
	size_t tPixels = (size_t)m_aiStkSize[0] * m_aiStkSize[1];
	dim3 aBlockDim(64, 1, 1);
	dim3 aGridDim((m_iNumTargets + aBlockDim.x - 1) / aBlockDim.x,
	   iNumCands, 1);
	mGScan<<<aGridDim, aBlockDim>>>(m_gfImgs + iTilt * tPixels,
	   m_aiStkSize[0], m_aiStkSize[1], m_gfTargets, m_iNumTargets,
	   m_iHalf, m_iStep, m_gCands, fBoxWeight, fImgWeight, 
	   m_gfBoxes, m_gfSigmas);
	cudaDeviceSynchronize();
	cudaMemcpy(pfSigmas, m_gfSigmas, 
	   sizeof(float) * m_iNumTargets * iNumCands, cudaMemcpyDefault);
}

#include "CFeatAlignInc.h"
#include <algorithm>

using namespace McAreTomo::AreTomo::FeatAlign;

//--------------------------------------------------------------------
// 1. A voxel is a peak if it exceeds fMinVal and all 26 neighbors.
//    Voxels on the volume surface are skipped.
// 2. giCount[0] counts all peaks even when giPeaks is full.
//--------------------------------------------------------------------
static __global__ void mGFindPeaks
(	float* gfVol, 
	int iSizeX, 
	float fMinVal,
	int* giPeaks, 
	int iMaxPeaks, 
	int* giCount
)
{	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y, z = blockIdx.z;
	if(x < 1 || x >= iSizeX - 1) return;
	if(y < 1 || y >= (int)gridDim.y - 1) return;
	if(z < 1 || z >= (int)gridDim.z - 1) return;
	//---------------------------
	int iSizeXY = iSizeX * gridDim.y;
	int iVoxel = z * iSizeXY + y * iSizeX + x;
	float fVal = gfVol[iVoxel];
	if(!(fVal > fMinVal)) return;
	//---------------------------
	for(int k=-1; k<=1; k++)
	{	for(int j=-1; j<=1; j++)
		{	for(int i=-1; i<=1; i++)
			{	if(i == 0 && j == 0 && k == 0) continue;
				int iN = iVoxel + k * iSizeXY 
				   + j * iSizeX + i;
				if(gfVol[iN] >= fVal) return;
			}
		}
	}
	//---------------------------
	int iPeak = atomicAdd(giCount, 1);
	if(iPeak < iMaxPeaks) giPeaks[iPeak] = iVoxel;
}

GFindPeaks3D::GFindPeaks3D(void)
{
}

GFindPeaks3D::~GFindPeaks3D(void)
{
}

int GFindPeaks3D::DoIt
(	float* gfVol, 
	int* piVolSize, 
	float fMinVal,
	int* piPeaks, 
	int iMaxPeaks
)
{	int* giPeaks = 0L;
	size_t tBytes = sizeof(int) * (iMaxPeaks + 1);
	if(cudaMalloc(&giPeaks, tBytes) != cudaSuccess) return 0;
	cudaMemset(giPeaks, 0, tBytes);
	int* giCount = giPeaks + iMaxPeaks;
	//-----------------
	dim3 aBlockDim(128, 1, 1);
	dim3 aGridDim((piVolSize[0] + aBlockDim.x - 1) / aBlockDim.x,
	   piVolSize[1], piVolSize[2]);
	mGFindPeaks<<<aGridDim, aBlockDim>>>(gfVol, piVolSize[0],
	   fMinVal, giPeaks, iMaxPeaks, giCount);
	//-----------------
	int iCount = 0;
	cudaMemcpy(&iCount, giCount, sizeof(int), cudaMemcpyDefault);
	if(iCount > iMaxPeaks)
	{	printf("Warning: %d peaks found, only %d are used.\n",
		   iCount, iMaxPeaks);
		iCount = iMaxPeaks;
	}
	if(iCount > 0) cudaMemcpy(piPeaks, giPeaks, 
	   sizeof(int) * iCount, cudaMemcpyDefault);
	cudaFree(giPeaks);
	//-----------------------------------------------
	// The order from atomicAdd varies between runs.
	//-----------------------------------------------
	std::sort(piPeaks, piPeaks + iCount);
	return iCount;
}

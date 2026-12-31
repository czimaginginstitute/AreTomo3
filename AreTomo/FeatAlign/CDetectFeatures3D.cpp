#include "CFeatAlignInc.h"
#include <memory.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <algorithm>

using namespace McAreTomo::AreTomo::FeatAlign;

static bool sbHigherScore(const CFeature3D& a, const CFeature3D& b)
{
	return a.m_fScore > b.m_fScore;
}

static int sCalcBin(float fVal, float fMin, float fMax, int iBins)
{
	int iBin = (int)((fVal - fMin) / (fMax - fMin + 1e-6f) * iBins);
	if(iBin < 0) return 0;
	if(iBin >= iBins) return iBins - 1;
	return iBin;
}

CDetectFeatures3D::CDetectFeatures3D(void)
{
	m_pGeom = 0L;
	m_pfScores = 0L;
	m_pfIsotropy = 0L;
	m_pfDensity = 0L;
	m_ppfScores = 0L;
}

CDetectFeatures3D::~CDetectFeatures3D(void)
{
	this->Clean();
}

void CDetectFeatures3D::Clean(void)
{
	if(m_pfScores != 0L) delete[] m_pfScores;
	if(m_pfIsotropy != 0L) delete[] m_pfIsotropy;
	if(m_pfDensity != 0L) delete[] m_pfDensity;
	if(m_ppfScores != 0L) delete[] m_ppfScores;
	m_pfScores = 0L;
	m_pfIsotropy = 0L;
	m_pfDensity = 0L;
	m_ppfScores = 0L;
	m_aFeatures.clear();
}

bool CDetectFeatures3D::DoIt
(	float** ppfVol, 
	CFeatGeom* pGeom
)
{	this->Clean();
	m_pGeom = pGeom;
	if(!mCalcScores(ppfVol)) return false;
	//-----------------
	int iCandidates = m_aFeatures.size();
	std::stable_sort(m_aFeatures.begin(), m_aFeatures.end(), 
	   sbHigherScore);
	mRemoveNeighbors();
	int iSeparated = m_aFeatures.size();
	mSelect();
	//-----------------
	printf("3D features: %d peaks in sample, %d after spacing, "
	   "%d selected\n\n", iCandidates, iSeparated, 
	   (int)m_aFeatures.size());
	return true;
}

bool CDetectFeatures3D::mCalcScores(float** ppfVol)
{
	int* piSize = m_pGeom->m_aiVolSize;
	size_t tPixels = (size_t)piSize[0] * piSize[1];
	size_t tVoxels = tPixels * piSize[2];
	//-----------------------------------------------
	// Five buffers of the volume size.
	//-----------------------------------------------
	float* gfBuf = 0L;
	size_t tBytes = sizeof(float) * tVoxels * 5;
	if(cudaMalloc(&gfBuf, tBytes) != cudaSuccess)
	{	printf("Warning: 3D feature detection needs %.1f GB "
		   "GPU memory, not available.\n\n", tBytes * 1e-9);
		return false;
	}
	float* gfVol = gfBuf;
	float* gfBuf1 = gfBuf + tVoxels;
	float* gfScores = gfBuf + tVoxels * 2;
	float* gfBuf2 = gfBuf + tVoxels * 3;
	float* gfBuf3 = gfBuf + tVoxels * 4;
	//-----------------
	size_t tImgBytes = sizeof(float) * tPixels;
	for(int z=0; z<piSize[2]; z++)
	{	cudaMemcpy(gfVol + z * tPixels, ppfVol[z], tImgBytes, 
		   cudaMemcpyDefault);
	}
	//-----------------
	float fPixSize = m_pGeom->m_fVolPixSize;
	GBandPass3D aGBandPass;
	aGBandPass.DoIt(gfVol, gfBuf1, piSize, 
	   FeatParam::fMinRes / fPixSize,
	   FeatParam::fMaxRes / fPixSize, gfScores);
	//-----------------------------------------------
	// High-contrast features have low intensities.
	// Only the dark density is used in the scoring.
	//-----------------------------------------------
	mCalcDensity(gfScores, gfVol, gfBuf1);
	GKeepDark3D aGKeepDark;
	aGKeepDark.DoIt(gfScores, piSize);
	//-----------------
	// gfScores: smaller eigenvalue, gfBuf1: isotropy
	//-----------------
	float fBox = FeatParam::fBoxSize / fPixSize;
	float afSigmas[] = {fBox * 0.25f, fBox * 0.25f, fBox * 0.125f};
	float* apfProds[] = {gfVol, gfBuf2, gfBuf3};
	GStructScore3D aGStructScore;
	aGStructScore.DoIt(gfScores, gfBuf1, apfProds, piSize, afSigmas);
	//-----------------
	m_pfScores = new float[tVoxels];
	m_pfIsotropy = new float[tVoxels];
	m_ppfScores = new float*[piSize[2]];
	for(int z=0; z<piSize[2]; z++)
	{	m_ppfScores[z] = m_pfScores + z * tPixels;
	}
	size_t tVolBytes = sizeof(float) * tVoxels;
	cudaMemcpy(m_pfScores, gfScores, tVolBytes, cudaMemcpyDefault);
	cudaMemcpy(m_pfIsotropy, gfBuf1, tVolBytes, cudaMemcpyDefault);
	//-----------------------------------------------
	// Scale the scores to have 1 in the background.
	//-----------------------------------------------
	float fBackground = mCalcBackground();
	if(fBackground > 0)
	{	for(size_t i=0; i<tVoxels; i++) m_pfScores[i] /= fBackground;
		mFindCandidates(gfScores, FeatParam::fMinScore * fBackground);
	}
	else printf("Warning: no contrast in the volume for 3D feature "
	   "detection.\n\n");
	cudaFree(gfBuf);
	return true;
}

//--------------------------------------------------------------------
// Average density of the band-passed volume in the box of each voxel,
// in units of its std in the sample. Dark features are negative.
//--------------------------------------------------------------------
void CDetectFeatures3D::mCalcDensity
(	float* gfVol, 
	float* gfBuf1, 
	float* gfBuf2
)
{	int* piSize = m_pGeom->m_aiVolSize;
	size_t tVoxels = (size_t)piSize[0] * piSize[1] * piSize[2];
	float fBox = FeatParam::fBoxSize / m_pGeom->m_fVolPixSize;
	//-----------------------------------------------
	// Same weights as in the calculation of scores
	//-----------------------------------------------
	GConvolve3D aGConvolve;
	aGConvolve.SetSize(piSize);
	aGConvolve.SetGaussian(fBox * 0.25f);
	aGConvolve.DoIt(gfVol, gfBuf1, 0);
	aGConvolve.DoIt(gfBuf1, gfBuf2, 1);
	aGConvolve.SetGaussian(fBox * 0.125f);
	aGConvolve.DoIt(gfBuf2, gfBuf1, 2);
	m_pfDensity = new float[tVoxels];
	cudaMemcpy(m_pfDensity, gfBuf1, sizeof(float) * tVoxels, 
	   cudaMemcpyDefault);
	//-----------------
	std::vector<float> aVals;
	mGetSampleVals(m_pfDensity, aVals);
	if(aVals.empty()) return;
	double dSum = 0.0, dSum2 = 0.0;
	for(size_t i=0; i<aVals.size(); i++)
	{	dSum += aVals[i];
		dSum2 += (double)aVals[i] * aVals[i];
	}
	dSum /= aVals.size();
	double dVar = dSum2 / aVals.size() - dSum * dSum;
	if(dVar <= 0) return;
	float fScale = (float)(1.0 / sqrt(dVar));
	for(size_t i=0; i<tVoxels; i++) m_pfDensity[i] *= fScale;
}

//--------------------------------------------------------------------
// Voxels in the sample, excluding the x-y borders. Every 4th voxel in
// x and y is used.
//--------------------------------------------------------------------
void CDetectFeatures3D::mGetSampleVals
(	float* pfVol, 
	std::vector<float>& aVals
)
{	int* piSize = m_pGeom->m_aiVolSize;
	size_t tPixels = (size_t)piSize[0] * piSize[1];
	int iHalfBox = (int)(FeatParam::fBoxSize * 0.5f
	   / m_pGeom->m_fVolPixSize + 0.5f);
	aVals.clear();
	for(int z=0; z<piSize[2]; z++)
	{	float afVox[] = {0.0f, 0.0f, (float)z}, afCent[3] = {0.0f};
		m_pGeom->VoxToCent(afVox, afCent);
		if(afCent[2] < m_pGeom->m_afSlab[0]) continue;
		if(afCent[2] > m_pGeom->m_afSlab[1]) continue;
		float* pfSec = pfVol + z * tPixels;
		for(int y=iHalfBox; y<piSize[1]-iHalfBox; y+=4)
		{	for(int x=iHalfBox; x<piSize[0]-iHalfBox; x+=4)
			{	aVals.push_back(pfSec[y * piSize[0] + x]);
			}
		}
	}
}

//--------------------------------------------------------------------
// Median score in the sample.
//--------------------------------------------------------------------
float CDetectFeatures3D::mCalcBackground(void)
{
	std::vector<float> aVals;
	mGetSampleVals(m_pfScores, aVals);
	if(aVals.empty()) return 0.0f;
	size_t tHalf = aVals.size() / 2;
	std::nth_element(aVals.begin(), aVals.begin() + tHalf, aVals.end());
	return aVals[tHalf];
}

void CDetectFeatures3D::mFindCandidates(float* gfVol, float fMinVal)
{
	int iMaxPeaks = 1000000;
	int* piPeaks = new int[iMaxPeaks];
	GFindPeaks3D aGFindPeaks;
	int iNumPeaks = aGFindPeaks.DoIt(gfVol, m_pGeom->m_aiVolSize,
	   fMinVal, piPeaks, iMaxPeaks);
	//-----------------
	CFeature3D aFeature;
	for(int i=0; i<iNumPeaks; i++)
	{	if(!mGenFeature(piPeaks[i], &aFeature)) continue;
		m_aFeatures.push_back(aFeature);
	}
	delete[] piPeaks;
}

//--------------------------------------------------------------------
// Return false if the feature is too close to the x-y edges of the
// volume or the raw image. It may otherwise move out of the images
// that have large shifts. Also return false if it is outside
// the sample, or if its box extends outside the raw image at the
// reference tilt.
//--------------------------------------------------------------------
bool CDetectFeatures3D::mGenFeature(int iPeak, CFeature3D* pFeature)
{
	memset(pFeature, 0, sizeof(CFeature3D));
	int* piSize = m_pGeom->m_aiVolSize;
	int iPixels = piSize[0] * piSize[1];
	int aiVox[3] = {0};
	aiVox[2] = iPeak / iPixels;
	aiVox[1] = (iPeak % iPixels) / piSize[0];
	aiVox[0] = iPeak % piSize[0];
	//-----------------
	memcpy(pFeature->m_aiPeak, aiVox, sizeof(aiVox));
	mCalcCentroid(aiVox, pFeature->m_afVox);
	for(int i=0; i<2; i++)
	{	float fMargin = mCalcMargin(i);
		if(pFeature->m_afVox[i] < fMargin) return false;
		if(pFeature->m_afVox[i] > piSize[i] - 1 - fMargin) return false;
	}
	pFeature->m_fScore = mGetScore(aiVox[0], aiVox[1], aiVox[2]);
	pFeature->m_fIsotropy = m_pfIsotropy[iPeak];
	pFeature->m_fDensity = m_pfDensity[iPeak];
	//-----------------
	m_pGeom->VoxToCent(pFeature->m_afVox, pFeature->m_afCent);
	if(pFeature->m_afCent[2] < m_pGeom->m_afSlab[0]) return false;
	if(pFeature->m_afCent[2] > m_pGeom->m_afSlab[1]) return false;
	//-----------------
	m_pGeom->CentToRaw(pFeature->m_afCent, pFeature->m_afRaw);
	if(!m_pGeom->bInRaw(pFeature->m_afRaw, FeatParam::fEdgeMargin)) 
	{	return false;
	}
	return mBoxInRaw(pFeature->m_afVox);
}

//--------------------------------------------------------------------
// The margin is at least half of the box size.
//--------------------------------------------------------------------
float CDetectFeatures3D::mCalcMargin(int iAxis)
{
	float fHalfBox = FeatParam::fBoxSize * 0.5f / m_pGeom->m_fVolPixSize;
	return fmaxf(FeatParam::fEdgeMargin * m_pGeom->m_aiVolSize[iAxis], 
	   fHalfBox);
}

//--------------------------------------------------------------------
// The border of the raw image is an artificial edge in the volume.
// All four x-y corners of the box must be inside the raw image.
//--------------------------------------------------------------------
bool CDetectFeatures3D::mBoxInRaw(float* pfVox)
{
	float fHalfBox = FeatParam::fBoxSize * 0.5f / m_pGeom->m_fVolPixSize;
	for(int i=0; i<4; i++)
	{	float afVox[3] = {pfVox[0], pfVox[1], pfVox[2]};
		afVox[0] += (i % 2 == 0) ? -fHalfBox : fHalfBox;
		afVox[1] += (i / 2 == 0) ? -fHalfBox : fHalfBox;
		float afCent[3] = {0.0f}, afRaw[2] = {0.0f};
		m_pGeom->VoxToCent(afVox, afCent);
		m_pGeom->CentToRaw(afCent, afRaw);
		if(!m_pGeom->bInRaw(afRaw, 0.0f)) return false;
	}
	return true;
}

//--------------------------------------------------------------------
// 1. Center of mass of the scores above half of the peak score within
//    a sphere. It is less sensitive to noise than fitting the peak.
// 2. The sphere is moved to the new center and the calculation is
//    repeated.
//--------------------------------------------------------------------
void CDetectFeatures3D::mCalcCentroid(int* piPeak, float* pfVox)
{
	int* piSize = m_pGeom->m_aiVolSize;
	float fHalf = 0.5f * mGetScore(piPeak[0], piPeak[1], piPeak[2]);
	float fR = fmaxf(FeatParam::fCentRadius / m_pGeom->m_fVolPixSize, 1.5f);
	int iR = (int)ceilf(fR);
	for(int i=0; i<3; i++) pfVox[i] = piPeak[i];
	//-----------------
	for(int iter=0; iter<3; iter++)
	{	int aiC[3] = {0};
		for(int i=0; i<3; i++) aiC[i] = (int)(pfVox[i] + 0.5f);
		//----------------
		double adSum[3] = {0.0}, dSumW = 0.0;
		for(int z=-iR; z<=iR; z++)
		{	int iZ = aiC[2] + z;
			if(iZ < 0 || iZ >= piSize[2]) continue;
			for(int y=-iR; y<=iR; y++)
			{	int iY = aiC[1] + y;
				if(iY < 0 || iY >= piSize[1]) continue;
				for(int x=-iR; x<=iR; x++)
				{	int iX = aiC[0] + x;
					if(iX < 0 || iX >= piSize[0]) continue;
					float fX = iX - pfVox[0];
					float fY = iY - pfVox[1];
					float fZ = iZ - pfVox[2];
					if(fX * fX + fY * fY + fZ * fZ 
					   > fR * fR) continue;
					float fW = mGetScore(iX, iY, iZ) - fHalf;
					if(fW <= 0) continue;
					adSum[0] += fW * iX;
					adSum[1] += fW * iY;
					adSum[2] += fW * iZ;
					dSumW += fW;
				}
			}
		}
		if(dSumW <= 0) return;
		for(int i=0; i<3; i++) pfVox[i] = (float)(adSum[i] / dSumW);
	}
}

float CDetectFeatures3D::mGetScore(int x, int y, int z)
{
	return m_ppfScores[z][y * m_pGeom->m_aiVolSize[0] + x];
}

//--------------------------------------------------------------------
// Greedy non-maximum suppression. m_aFeatures has been sorted by
// score in descending order. Accepted features are binned into cells
// of fMinDist so that only adjacent cells are checked.
//--------------------------------------------------------------------
void CDetectFeatures3D::mRemoveNeighbors(void)
{
	float fMinDist = FeatParam::fMinDist / m_pGeom->m_fVolPixSize;
	int aiCells[3] = {0};
	for(int i=0; i<3; i++)
	{	aiCells[i] = (int)(m_pGeom->m_aiVolSize[i] / fMinDist) + 1;
	}
	std::vector<std::vector<int>> aCells(
	   aiCells[0] * aiCells[1] * aiCells[2]);
	std::vector<CFeature3D> aKept;
	//-----------------
	for(size_t f=0; f<m_aFeatures.size(); f++)
	{	float* pfVox = m_aFeatures[f].m_afVox;
		int aiC[3] = {0};
		for(int i=0; i<3; i++) 
		{	aiC[i] = (int)(pfVox[i] / fMinDist);
			aiC[i] = std::min(std::max(aiC[i], 0), aiCells[i] - 1);
		}
		//----------------
		bool bKeep = true;
		for(int n=0; n<27 && bKeep; n++)
		{	int x = aiC[0] + n % 3 - 1;
			int y = aiC[1] + (n / 3) % 3 - 1;
			int z = aiC[2] + n / 9 - 1;
			if(x < 0 || x >= aiCells[0]) continue;
			if(y < 0 || y >= aiCells[1]) continue;
			if(z < 0 || z >= aiCells[2]) continue;
			//---------------
			std::vector<int>& aCell = 
			   aCells[(z * aiCells[1] + y) * aiCells[0] + x];
			for(size_t k=0; k<aCell.size(); k++)
			{	float* pfK = aKept[aCell[k]].m_afVox;
				float fX = pfVox[0] - pfK[0];
				float fY = pfVox[1] - pfK[1];
				float fZ = pfVox[2] - pfK[2];
				float fR2 = fX * fX + fY * fY + fZ * fZ;
				if(fR2 >= fMinDist * fMinDist) continue;
				bKeep = false;
				break;
			}
		}
		if(!bKeep) continue;
		//----------------
		int iCell = (aiC[2] * aiCells[1] + aiC[1]) * aiCells[0] + aiC[0];
		aCells[iCell].push_back(aKept.size());
		aKept.push_back(m_aFeatures[f]);
	}
	m_aFeatures.swap(aKept);
}

//--------------------------------------------------------------------
// 1. Select from the high-contrast features first. The score limit
//    is lowered step by step to fMinScore. All features are selected
//    unless there are more than iMaxFeatures. CSelectTargets chooses
//    the targets from them.
// 2. m_aFeatures has been sorted in descending order of score.
//--------------------------------------------------------------------
void CDetectFeatures3D::mSelect(void)
{
	std::vector<CFeature3D> aAll, aTier;
	aAll.swap(m_aFeatures);
	size_t f = 0;
	float fMinScore = FeatParam::fGoodScore;
	while((int)m_aFeatures.size() < FeatParam::iMaxFeatures)
	{	aTier.clear();
		while(f < aAll.size() && aAll[f].m_fScore >= fMinScore)
		{	aTier.push_back(aAll[f]);
			f += 1;
		}
		mSelect(aTier);
		if(f >= aAll.size()) break;
		fMinScore -= FeatParam::fScoreStep;
	}
}

//--------------------------------------------------------------------
// 1. Divide the sample, without the x-y margins where no features are
//    allowed, into cells in x, y, and z. The cells take
//    turns to add their best remaining feature to m_aFeatures. In
//    each turn the cells having the fewest selected features go
//    first, and among them the one with the highest score.
// 2. The features hence cover the field of view and the thickness.
//--------------------------------------------------------------------
void CDetectFeatures3D::mSelect(std::vector<CFeature3D>& aFeatures)
{
	int iCellsX = FeatParam::iNumCellsX;
	int iCellsY = FeatParam::iNumCellsY;
	int iCellsXY = iCellsX * iCellsY;
	int* piSize = m_pGeom->m_aiVolSize;
	float fMarginX = mCalcMargin(0);
	float fMarginY = mCalcMargin(1);
	//-----------------
	std::vector<int> aCounts(iCellsXY * FeatParam::iNumLayers, 0);
	for(size_t f=0; f<m_aFeatures.size(); f++)
	{	CFeature3D& aF = m_aFeatures[f];
		aCounts[aF.m_iLayer * iCellsXY + aF.m_iCell] += 1;
	}
	//-----------------
	std::vector<std::vector<CFeature3D>> aRanks;
	for(size_t f=0; f<aFeatures.size(); f++)
	{	CFeature3D aFeature = aFeatures[f];
		int iX = sCalcBin(aFeature.m_afVox[0], fMarginX,
		   piSize[0] - 1 - fMarginX, iCellsX);
		int iY = sCalcBin(aFeature.m_afVox[1], fMarginY,
		   piSize[1] - 1 - fMarginY, iCellsY);
		aFeature.m_iCell = iY * iCellsX + iX;
		aFeature.m_iLayer = sCalcBin(aFeature.m_afCent[2],
		   m_pGeom->m_afSlab[0], m_pGeom->m_afSlab[1], 
		   FeatParam::iNumLayers);
		//----------------
		int i = aFeature.m_iLayer * iCellsXY + aFeature.m_iCell;
		size_t tRank = aCounts[i];
		aCounts[i] += 1;
		if(tRank >= aRanks.size()) aRanks.resize(tRank + 1);
		aRanks[tRank].push_back(aFeature);
	}
	//-----------------
	for(size_t r=0; r<aRanks.size(); r++)
	{	for(size_t i=0; i<aRanks[r].size(); i++)
		{	if((int)m_aFeatures.size() >= FeatParam::iMaxFeatures)
			{	return;
			}
			m_aFeatures.push_back(aRanks[r][i]);
		}
	}
}

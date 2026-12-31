#include "CFeatAlignInc.h"
#include "../MrcUtil/CMrcUtilInc.h"
#include <stdio.h>
#include <math.h>
#include <algorithm>
#include <random>

using namespace McAreTomo::AreTomo::FeatAlign;

static bool sbHigherSignif(const CFeature3D& a, const CFeature3D& b)
{
	return a.m_fSignif > b.m_fSignif;
}

CSelectTargets::CSelectTargets(void)
{
	m_pGeom = 0L;
	m_iNthGpu = 0;
	m_iNumTilts = 0;
	m_fMean = 0.0f;
	m_fStd = 0.0f;
}

CSelectTargets::~CSelectTargets(void)
{
}

//--------------------------------------------------------------------
// 1. Voxels between two samples in the boxes. The spacing suits the
//    resolution of the band-pass.
// 2. The same boxes are used in the selection and in CRefineTilts.
//--------------------------------------------------------------------
bool CSelectTargets::SetupBoxes
(	GTargetSigma* pGSigma,
	CFeatGeom* pGeom,
	std::vector<CFeature3D>& aFeatures,
	MD::CTiltSeries* pAlnSeries,
	int iMaxCands
)
{	int iNumTargets = aFeatures.size();
	std::vector<float> aTargets(iNumTargets * 3);
	for(int i=0; i<iNumTargets; i++)
	{	for(int k=0; k<3; k++)
		{	aTargets[3 * i + k] = aFeatures[i].m_afCent[k] 
			   / pGeom->m_afBinning[k];
		}
	}
	//-----------------
	float fPixSize = pGeom->m_fVolPixSize;
	int iStep = std::max((int)(RefineParam::fBoxStep / fPixSize), 1);
	int iHalf = (int)(FeatParam::fBoxSize * 0.5f / fPixSize / iStep + 0.5f);
	iHalf = std::max(iHalf, 3);
	bool bOk = pGSigma->Setup(pAlnSeries->m_aiStkSize, aTargets.data(),
	   iNumTargets, iHalf, iStep, iMaxCands);
	if(!bOk) return false;
	//-----------------
	for(int t=0; t<pAlnSeries->m_aiStkSize[2]; t++)
	{	pGSigma->SetImage(t, (float*)pAlnSeries->GetFrame(t),
		   FeatParam::fMinRes / fPixSize, FeatParam::fMaxRes / fPixSize);
	}
	return true;
}

//--------------------------------------------------------------------
// 1. Select the features whose sigma, i.e. the standard deviation of
//    the 3D density in the box, is significantly higher than the
//    background. The number of targets hence depends on the sample.
// 2. The background is the sigma of the same boxes after each tilt
//    image is shifted randomly. The images have the same content but
//    do not agree with each other any more.
// 3. m_fSignif = (sigma - mean of background) / std of background.
// 4. If GPU memory is insufficient, features are selected by score.
//--------------------------------------------------------------------
void CSelectTargets::DoIt
(	int iNthGpu,
	CFeatGeom* pGeom,
	std::vector<CFeature3D>& aFeatures,
	MD::CTiltSeries* pAlnSeries
)
{	m_iNthGpu = iNthGpu;
	m_pGeom = pGeom;
	m_iNumTilts = pAlnSeries->m_aiStkSize[2];
	m_fMean = 0.0f;
	m_fStd = 0.0f;
	if(aFeatures.empty()) return;
	//-----------------
	int iNumCands = aFeatures.size();
	std::vector<CFeature3D> aSelected;
	if(!SetupBoxes(&m_aGSigma, pGeom, aFeatures, pAlnSeries, 1))
	{	for(int i=0; i<iNumCands; i++)
		{	if(aFeatures[i].m_fScore < FeatParam::fGoodScore) continue;
			aSelected.push_back(aFeatures[i]);
		}
		aFeatures.swap(aSelected);
		printf("Warning (GPU %d): not enough GPU memory to calculate "
		   "sigmas, %d of %d 3D features selected by score.\n\n",
		   m_iNthGpu, (int)aFeatures.size(), iNumCands);
		return;
	}
	//-----------------
	std::vector<float> aShifts(m_iNumTilts * 2, 0.0f);
	std::vector<float> aSigmas(iNumCands);
	mCalcSigmas(aShifts, aSigmas);
	mCalcBackground(iNumCands);
	m_aGSigma.Clean();
	//-----------------
	for(int i=0; i<iNumCands; i++)
	{	CFeature3D& aF = aFeatures[i];
		aF.m_fSigma = aSigmas[i];
		if(m_fStd > 0) aF.m_fSignif = (aF.m_fSigma - m_fMean) / m_fStd;
		if(aF.m_fSignif < FeatParam::fMinSignif) continue;
		aSelected.push_back(aF);
	}
	std::stable_sort(aSelected.begin(), aSelected.end(), sbHigherSignif);
	aFeatures.swap(aSelected);
	//-----------------
	printf("GPU %d: 3D targets: %d of %d features have significant sigma\n"
	   "  background %.3f +/- %.3f, selected above %.3f\n\n", m_iNthGpu,
	   (int)aFeatures.size(), iNumCands, m_fMean, m_fStd, 
	   m_fMean + FeatParam::fMinSignif * m_fStd);
}

void CSelectTargets::mCalcSigmas
(	std::vector<float>& aShifts,
	std::vector<float>& aSigmas
)
{	MAM::CAlignParam* pAlnParam = MAM::CAlignParam::GetInstance(m_iNthGpu);
	m_aGSigma.ClearBoxes();
	for(int t=0; t<m_iNumTilts; t++)
	{	m_aGSigma.AddProj(t, pAlnParam->GetTilt(t), 
		   &aShifts[2 * t], 1.0f);
	}
	// sigmas of the boxes only, no image is added.
	float afCand[3] = {0.0f};
	m_aGSigma.Scan(0, afCand, 1, 1.0f, 0.0f, aSigmas.data());
}

//--------------------------------------------------------------------
// 1. Mean and std of the background from all features and all sets of
//    random shifts.
// 2. The shifts are limited to keep the boxes inside the images. They
//    are at least up to half of the box size in small images.
// 3. The seed is fixed to have the same results in repeated runs.
//--------------------------------------------------------------------
void CSelectTargets::mCalcBackground(int iNumCands)
{
	float afRange[2] = {0.0f};
	float fHalfBox = FeatParam::fBoxSize * 0.5f / m_pGeom->m_fVolPixSize;
	for(int i=0; i<2; i++)
	{	afRange[i] = fmaxf(FeatParam::fEdgeMargin 
		   * m_pGeom->m_aiVolSize[i] - fHalfBox, fHalfBox);
	}
	//-----------------
	std::mt19937 aRandom(20261227);
	std::vector<float> aShifts(m_iNumTilts * 2), aSigmas(iNumCands);
	double dSum = 0.0, dSum2 = 0.0;
	for(int n=0; n<FeatParam::iNumBackgrounds; n++)
	{	for(int i=0; i<m_iNumTilts*2; i++)
		{	double dRand = aRandom() / 4294967296.0; // [0, 1)
			aShifts[i] = (float)(2.0 * dRand - 1.0) * afRange[i % 2];
		}
		mCalcSigmas(aShifts, aSigmas);
		for(int i=0; i<iNumCands; i++)
		{	dSum += aSigmas[i];
			dSum2 += (double)aSigmas[i] * aSigmas[i];
		}
	}
	double dCount = (double)iNumCands * FeatParam::iNumBackgrounds;
	dSum /= dCount;
	m_fMean = (float)dSum;
	m_fStd = (float)sqrt(fmax(dSum2 / dCount - dSum * dSum, 0.0));
}

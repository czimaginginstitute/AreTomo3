#include "CFeatAlignInc.h"
#include "../MrcUtil/CMrcUtilInc.h"
#include <stdio.h>

using namespace McAreTomo::AreTomo::FeatAlign;

CFeatAlignMain::CFeatAlignMain(void)
{
	m_fSampleZ = 0.0f;
}

CFeatAlignMain::~CFeatAlignMain(void)
{
}

//--------------------------------------------------------------------
// 1. Generate a binned volume from the globally aligned tilt series
//    and detect high-contrast 3D features in it.
// 2. The features with significant sigma are the targets of the
//    refinement of tilt angles (m_aTargets). There can be very few. The
//    patch alignment hence chooses from all features (m_aFeatures).
// 3. -RefineTilt 0: only the features are detected. -RefineTilt 1: tilt
//    angles and global shifts are refined and applied if they pass the
//    checks. The volume, the targets, and the results are saved for
//    offline review if -TmpDir is given.
//--------------------------------------------------------------------
bool CFeatAlignMain::DoIt(int iNthGpu)
{
	m_aFeatures.clear();
	m_aTargets.clear();
	CAtInput* pAtInput = CAtInput::GetInstance();
	CFeatGeom aGeom;
	CGenVolume aGenVolume;
	MD::CTiltSeries* pVol = aGenVolume.DoIt(iNthGpu, &aGeom);
	m_fSampleZ = 0.5f * (aGeom.m_afSlab[0] + aGeom.m_afSlab[1]);
	//-----------------
	CDetectFeatures3D aDetect;
	bool bDetected = aDetect.DoIt(pVol->GetImages(), &aGeom);
	if(!bDetected)
	{	delete pVol;
		return false;
	}
	m_aFeatures = aDetect.m_aFeatures;
	if(pAtInput->m_iRefineTilt == 0)
	{	delete pVol;
		return false;
	}
	//-----------------
	CSelectTargets aSelectTargets;
	aSelectTargets.DoIt(iNthGpu, &aGeom, aDetect.m_aFeatures,
	   aGenVolume.GetAlnSeries());
	m_aTargets = aDetect.m_aFeatures;
	if((int)m_aTargets.size() < FeatParam::iMinFeatures)
	{	printf("Warning (GPU %d): only %d 3D features selected.\n\n",
		   iNthGpu, (int)m_aTargets.size());
	}
	//-----------------
	CSaveFeatures aSaveFeatures;
	aSaveFeatures.DoIt(iNthGpu, &aGeom, m_aTargets,
	   &aSelectTargets, pVol->GetImages(), aDetect.GetScoreVol());
	delete pVol;
	//-----------------
	CRefineTilts aRefineTilts;
	bool bGood = aRefineTilts.DoIt(iNthGpu, &aGeom, 
	   m_aTargets, aGenVolume.GetAlnSeries());
	if(!bGood) return false;
	aRefineTilts.Apply();
	return true;
}

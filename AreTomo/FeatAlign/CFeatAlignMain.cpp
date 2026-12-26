#include "CFeatAlignInc.h"
#include "../MrcUtil/CMrcUtilInc.h"
#include <stdio.h>

using namespace McAreTomo::AreTomo::FeatAlign;

CFeatAlignMain::CFeatAlignMain(void)
{
}

CFeatAlignMain::~CFeatAlignMain(void)
{
}

//--------------------------------------------------------------------
// 1. Generate a binned volume from the globally aligned tilt series
//    and detect high-contrast 3D features in it.
// 2. The volume and the features are saved for offline review.
// 3. -RefineTilt 2: tilt angles are refined and saved for review, the
//    alignment parameters are not changed. -RefineTilt 3: the refined
//    angles are also applied if they pass the checks.
//--------------------------------------------------------------------
bool CFeatAlignMain::DoIt(int iNthGpu)
{
	CAtInput* pAtInput = CAtInput::GetInstance();
	CFeatGeom aGeom;
	CGenVolume aGenVolume;
	MD::CTiltSeries* pVol = aGenVolume.DoIt(iNthGpu, &aGeom);
	//-----------------
	CDetectFeatures3D aDetect;
	bool bDetected = aDetect.DoIt(pVol->GetImages(), &aGeom);
	if(!bDetected)
	{	delete pVol;
		return false;
	}
	if((int)aDetect.m_aFeatures.size() < FeatParam::iMinFeatures)
	{	printf("Warning (GPU %d): only %d 3D features detected.\n\n",
		   iNthGpu, (int)aDetect.m_aFeatures.size());
	}
	//-----------------
	CSaveFeatures aSaveFeatures;
	aSaveFeatures.DoIt(iNthGpu, &aGeom, aDetect.m_aFeatures,
	   pVol->GetImages(), aDetect.GetScoreVol());
	delete pVol;
	if(pAtInput->m_iRefineTilt < 2) return false;
	//-----------------
	CRefineTilts aRefineTilts;
	bool bGood = aRefineTilts.DoIt(iNthGpu, &aGeom, 
	   aDetect.m_aFeatures, aGenVolume.GetAlnSeries());
	if(!bGood || pAtInput->m_iRefineTilt < 3) return false;
	aRefineTilts.Apply();
	return true;
}

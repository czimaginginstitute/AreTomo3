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
// 2. The volume and the features are saved for offline review. The
//    alignment parameters are not changed.
//--------------------------------------------------------------------
void CFeatAlignMain::DoIt(int iNthGpu)
{
	CAtInput* pAtInput = CAtInput::GetInstance();
	if(pAtInput->m_iRefineTilt > 1)
	{	printf("GPU %d: tilt angle refinement is not implemented yet."
		   " 3D features are detected and saved only.\n\n", iNthGpu);
	}
	//-----------------
	CFeatGeom aGeom;
	CGenVolume aGenVolume;
	MD::CTiltSeries* pVol = aGenVolume.DoIt(iNthGpu, &aGeom);
	//-----------------
	CDetectFeatures3D aDetect;
	bool bDetected = aDetect.DoIt(pVol->GetImages(), &aGeom);
	if(!bDetected)
	{	delete pVol;
		return;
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
}

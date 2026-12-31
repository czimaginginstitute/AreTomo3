#include "CPatchAlignInc.h"
#include "../CAreTomoInc.h"
#include "../Correct/CCorrectInc.h"
#include "../ProjAlign/CProjAlignInc.h"
#include "../Massnorm/CMassNormInc.h"
#include <memory.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <stdio.h>

using namespace McAreTomo::AreTomo::PatchAlign;

CLocalAlign::CLocalAlign(void)
{
	m_pProjAlignMain = 0L;
}

CLocalAlign::~CLocalAlign(void)
{
	if(m_pProjAlignMain != 0L) delete m_pProjAlignMain;
	m_pProjAlignMain = 0L;
}

void CLocalAlign::Setup(int iNthGpu)
{	
	if(m_pProjAlignMain != 0L) delete m_pProjAlignMain;
	m_pProjAlignMain = new ProjAlign::CProjAlignMain;
	m_iNthGpu = iNthGpu;
}

//--------------------------------------------------------------------
// 1. pAlignParam: a copy of the global alignment. On return its shifts
//    are the measured positions of the target in all tilt images,
//    relative to the image centers.
// 2. The measurement starts from the positions projected from the 3D
//    coordinates of the target. The global shifts are included.
//--------------------------------------------------------------------
void CLocalAlign::DoIt(MAM::CAlignParam* pAlignParam, int iTgt)
{	
	CPatchTargets* pPatchTargets = CPatchTargets::GetInstance(m_iNthGpu);
	float afUV[2] = {0.0f};
	for(int i=0; i<pAlignParam->m_iNumFrames; i++)
	{	pPatchTargets->Project(iTgt, i, pAlignParam, afUV);
		pAlignParam->AddShift(i, afUV);
	}
	//---------------------------
	ProjAlign::CParam* pParam = ProjAlign::CParam::GetInstance(m_iNthGpu);
	pParam->m_fXcfSize = 1024.0f;
	pParam->m_afMaskSize[0] = 0.8f;
	pParam->m_afMaskSize[1] = 0.8f;
	//-----------------
	m_pProjAlignMain->Set0(400.0f, m_iNthGpu);
	m_pProjAlignMain->Set1(pParam);
	m_pProjAlignMain->Set2(true);
	//-----------------
	// z of the target is included in the shifts.
	//-----------------
	pAlignParam->SetRotationCenterZ(0.0f);
	float fLastErr = m_pProjAlignMain->DoIt(pAlignParam);
	MAM::CAlignParam* pLastParam = pAlignParam->GetCopy();
	//---------------------------
	pParam->m_fXcfSize = 2048.0f;
	m_pProjAlignMain->Set0(400.0f, m_iNthGpu);
	m_pProjAlignMain->Set1(pParam);
	//---------------------------
	int iIterations = 2;
	int iLastIter = iIterations - 1;
	for(int i=0; i<iIterations; i++)
	{	pParam->m_afMaskSize[0] = 0.5f;
		pParam->m_afMaskSize[1] = 0.5f;
		m_pProjAlignMain->Set1(pParam);
		//-------------------
		float fErr = m_pProjAlignMain->DoIt(pAlignParam);
		//-------------------
		if(fErr < fLastErr)
		{	pLastParam->Set(pAlignParam);
			fLastErr = fErr; 
		}
		else
		{	pAlignParam->Set(pLastParam);
		}
	}
	delete pLastParam;
}


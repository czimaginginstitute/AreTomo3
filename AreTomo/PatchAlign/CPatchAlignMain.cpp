#include "CPatchAlignInc.h"
#include "../MrcUtil/CMrcUtilInc.h"
#include <memory.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <stdio.h>

using namespace McAreTomo::AreTomo::PatchAlign;

CPatchAlignMain* CPatchAlignMain::m_pInstances = 0L;
int CPatchAlignMain::m_iNumGpus = 0;

void CPatchAlignMain::CreateInstances(int iNumGpus)
{
	if(m_iNumGpus == iNumGpus) return;
	if(m_pInstances != 0L) delete[] m_pInstances;
	m_pInstances = new CPatchAlignMain[iNumGpus];
	for(int i=0; i<iNumGpus; i++)
	{	m_pInstances[i].m_iNthGpu = i;
	}
	m_iNumGpus = iNumGpus;
	//-----------------
	CPatchTargets::CreateInstances(iNumGpus);
}

void CPatchAlignMain::DeleteInstances(void)
{
	if(m_pInstances == 0L) return;
	delete[] m_pInstances;
	m_pInstances = 0L;
	m_iNumGpus = 0;
	//-----------------
	CPatchTargets::DeleteInstances();
}

CPatchAlignMain* CPatchAlignMain::GetInstance(int iNthGpu)
{
	return &m_pInstances[iNthGpu];
}

CPatchAlignMain::CPatchAlignMain(void)
{
}

CPatchAlignMain::~CPatchAlignMain(void)
{
}

void CPatchAlignMain::DoIt(void)
{	
	MD::CTsPackage* pPkg = MD::CTsPackage::GetInstance(m_iNthGpu);
	m_pTiltSeries = pPkg->GetSeries(0);
	m_pFullParam = MAM::CAlignParam::GetInstance(m_iNthGpu);
	m_pLocalParam = MAM::CLocalAlignParam::GetInstance(m_iNthGpu);
	m_pPatchShifts = MAM::CPatchShifts::GetInstance(m_iNthGpu);
	CPatchTargets* pPatchTargets = CPatchTargets::GetInstance(m_iNthGpu);
	//-----------------
	m_pLocalParam->Setup(m_pTiltSeries->m_aiStkSize[2],
	   pPatchTargets->m_iNumTgts);
	//-----------------
	m_pPatchShifts->Setup(pPatchTargets->m_iNumTgts, 
	   m_pTiltSeries->m_aiStkSize[2]);
	//-----------------
	m_pLocalAlign = new CLocalAlign;
	m_pLocalAlign->Setup(m_iNthGpu);
	for(int i=0; i<pPatchTargets->m_iNumTgts; i++)
	{	mAlignStack(i);
	}
	//-----------------
	CFitPatchShifts aFitPatchShifts;
	aFitPatchShifts.Setup(m_pFullParam, pPatchTargets);
	aFitPatchShifts.DoIt(m_pPatchShifts, m_pLocalParam);
	pPatchTargets->SaveCsv();
	//-----------------
	delete m_pLocalAlign; 
	m_pLocalAlign = 0L;
}

void CPatchAlignMain::mAlignStack(int iPatch)
{
	CPatchTargets* pPatchTargets = CPatchTargets::GetInstance(m_iNthGpu);
	int iLeft = pPatchTargets->m_iNumTgts - 1 - iPatch;
	//------------------
	CPatchTarget* pTarget = pPatchTargets->GetTarget(iPatch);
	//-----------------------------------------------
	// GetCopy does not copy the reference frame. The
	// projection matching must start from the same
	// image as in the global alignment.
	//-----------------------------------------------
	MAM::CAlignParam* pAlignParam = m_pFullParam->GetCopy();
	pAlignParam->m_iRefFrm = m_pFullParam->GetRefFrame();
	//------------------
	printf("Align 3D target at (%.0f, %.0f, %.0f), %d targets left\n", 
	   pTarget->m_afCent[0], pTarget->m_afCent[1], 
	   pTarget->m_afCent[2], iLeft);
	m_pLocalAlign->DoIt(pAlignParam, iPatch);
	m_pPatchShifts->SetRawShift(iPatch, pAlignParam);
	//-----------------
	/*
	CInput* pInput = CInput::GetInstance();
	char* pcLogFile = pInput->GetLogFile("PatchStack.txt", &iPatch);
	pAlignParam->LogShift(pcLogFile);
	if(pcLogFile != 0L) delete[] pcLogFile;
	*/
}


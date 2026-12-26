#include "CFeatAlignInc.h"
#include "../MrcUtil/CMrcUtilInc.h"
#include "../Correct/CCorrectInc.h"
#include "../Recon/CReconInc.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

using namespace McAreTomo::AreTomo::FeatAlign;

CGenVolume::CGenVolume(void)
{
	m_pAlnSeries = 0L;
}

CGenVolume::~CGenVolume(void)
{
	this->Clean();
}

void CGenVolume::Clean(void)
{
	if(m_pAlnSeries != 0L) delete m_pAlnSeries;
	m_pAlnSeries = 0L;
}

MD::CTiltSeries* CGenVolume::DoIt(int iNthGpu, CFeatGeom* pGeom)
{
	this->Clean();
	MD::CTsPackage* pTsPkg = MD::CTsPackage::GetInstance(iNthGpu);
	MD::CTiltSeries* pRawSeries = pTsPkg->GetSeries(0);
	MAM::CAlignParam* pAlnParam = MAM::CAlignParam::GetInstance(iNthGpu);
	//-----------------
	pGeom->m_fRawPixSize = pRawSeries->m_fPixSize;
	pGeom->m_aiRawSize[0] = pRawSeries->m_aiStkSize[0];
	pGeom->m_aiRawSize[1] = pRawSeries->m_aiStkSize[1];
	pGeom->m_iRefFrm = pAlnParam->GetRefFrame();
	pGeom->m_iRefSec = pAlnParam->GetSecIndex(pGeom->m_iRefFrm);
	pGeom->m_fRefTilt = pAlnParam->GetTilt(pGeom->m_iRefFrm);
	pGeom->m_fTiltAxis = pAlnParam->GetTiltAxis(pGeom->m_iRefFrm);
	pAlnParam->GetShift(pGeom->m_iRefFrm, pGeom->m_afRefShift);
	pGeom->m_afSlab[0] = pAlnParam->m_iOffsetZ 
	   - pAlnParam->m_iThickness * 0.5f;
	pGeom->m_afSlab[1] = pAlnParam->m_iOffsetZ 
	   + pAlnParam->m_iThickness * 0.5f;
	//-----------------------------------------------
	// 1) Align and bin the tilt series. Local
	// alignment has not been done yet.
	//-----------------------------------------------
	float fBin = FeatParam::fVolPixSize / pRawSeries->m_fPixSize;
	fBin = fmaxf(fBin, 1.0f);
	//-----------------
	MAC::CCorrTomoStack* pCorrTomoStack = new MAC::CCorrTomoStack;
	bool bFFTCrop = true, bRandFill = true, bForRecon = true;
	bool bShiftOnly = true, bIntCor = true, bRWeight = true;
	pCorrTomoStack->Set0(iNthGpu);
	pCorrTomoStack->Set1(0, pGeom->m_fTiltAxis);
	pCorrTomoStack->Set2(fBin, bFFTCrop, bRandFill);
	pCorrTomoStack->Set3(!bShiftOnly, !bIntCor, !bRWeight);
	pCorrTomoStack->Set4(bForRecon);
	pCorrTomoStack->DoIt(0, 0L);
	pCorrTomoStack->GetBinning(pGeom->m_afBinning);
	pGeom->m_afBinning[2] = pGeom->m_afBinning[0];
	m_pAlnSeries = pCorrTomoStack->GetCorrectedStack(true);
	delete pCorrTomoStack;
	pGeom->m_fVolPixSize = pRawSeries->m_fPixSize * pGeom->m_afBinning[0];
	//-----------------------------------------------
	// 2) The volume is centered at the rotation
	// axis, the sample may not be.
	//-----------------------------------------------
	float fRawZ = pAlnParam->m_iThickness 
	   + 2.0f * abs(pAlnParam->m_iOffsetZ)
	   + FeatParam::fExtZ / pRawSeries->m_fPixSize;
	int iVolZ = (int)(fRawZ / pGeom->m_afBinning[2]) / 2 * 2;
	//-----------------
	CAtInput* pAtInput = CAtInput::GetInstance();
	int iNumTilts = m_pAlnSeries->m_aiStkSize[2];
	int iIters = pAtInput->m_aiSartParam[0];
	int iSubsets = iNumTilts / pAtInput->m_aiSartParam[1];
	if(iSubsets < 1) iSubsets = 1;
	//-----------------------------------------------
	// SART is used since it enforces positivity.
	//-----------------------------------------------
	Recon::CDoSartRecon* pDoSartRecon = new Recon::CDoSartRecon;
	MD::CTiltSeries* pVolXZY = pDoSartRecon->DoIt(m_pAlnSeries, 
	   pAlnParam, 0, iNumTilts, iVolZ, iIters, iSubsets);
	delete pDoSartRecon;
	mCheckPositivity(pVolXZY);
	//-----------------
	pVolXZY->m_fPixSize = pGeom->m_fVolPixSize;
	MD::CTiltSeries* pVolXYZ = pVolXZY->FlipVol(true);
	delete pVolXZY;
	//-----------------
	for(int i=0; i<3; i++) 
	{	pGeom->m_aiVolSize[i] = pVolXYZ->m_aiStkSize[i];
	}
	printf("GPU %d: 3D feature volume %d x %d x %d, %.2f A/pixel\n\n",
	   iNthGpu, pGeom->m_aiVolSize[0], pGeom->m_aiVolSize[1],
	   pGeom->m_aiVolSize[2], pGeom->m_fVolPixSize);
	return pVolXYZ;
}

//--------------------------------------------------------------------
// SART sets negative voxels to zero. Many zeros mean that the tilt
// images are not positive.
//--------------------------------------------------------------------
void CGenVolume::mCheckPositivity(MD::CTiltSeries* pVol)
{
	size_t tZeros = 0, tVoxels = 0;
	int iPixels = pVol->m_aiStkSize[0] * pVol->m_aiStkSize[1];
	for(int i=0; i<pVol->m_aiStkSize[2]; i++)
	{	float* pfImg = (float*)pVol->GetFrame(i);
		for(int j=0; j<iPixels; j++)
		{	if(pfImg[j] <= 0) tZeros += 1;
		}
		tVoxels += iPixels;
	}
	float fRatio = tZeros / (float)tVoxels;
	if(fRatio < 0.1f) return;
	printf("Warning: %.0f%% of voxels are zero in the 3D feature volume. "
	   "Tilt images may not be positive.\n\n", fRatio * 100.0f);
}

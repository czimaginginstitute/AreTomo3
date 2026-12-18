#include "CMrcUtilInc.h"
#include <memory.h>
#include <stdio.h>
#include <math.h>

using namespace McAreTomo::AreTomo::MrcUtil;

//--------------------------------------------------------------------
// 1. s_fMinTilt: only images with |tilt| above it are tested.
// 2. s_fShiftFact: tolerance as a fraction of the smaller image
//    dimension, which is further divided by cos(tilt). It is
//    compared against the shift magnitude.
//--------------------------------------------------------------------
static float s_fMinTilt = 20.0f;
static float s_fShiftFact = 0.2f;
static float s_fD2R = 0.0174533f;

CDetectLargeShifts::CDetectLargeShifts(void)
{
	m_iNthGpu = 0;
	m_iNumFrms = 0;
	m_piRawIdxs = 0L;
	m_pbBadImgs = 0L;
}

CDetectLargeShifts::~CDetectLargeShifts(void)
{
	mClean();
}

void CDetectLargeShifts::mClean(void)
{
	if(m_piRawIdxs != 0L) delete[] m_piRawIdxs;
	if(m_pbBadImgs != 0L) delete[] m_pbBadImgs;
	m_piRawIdxs = 0L;
	m_pbBadImgs = 0L;
}

void CDetectLargeShifts::DoIt(int iNthGpu)
{
	mClean();
	m_iNthGpu = iNthGpu;
	//-----------------
	CAlignParam* pAlnParam = CAlignParam::GetInstance(m_iNthGpu);
	m_iNumFrms = pAlnParam->m_iNumFrames;
	if(m_iNumFrms <= 0) return;
	//-----------------
	m_piRawIdxs = new int[m_iNumFrms];
	m_pbBadImgs = new bool[m_iNumFrms];
	memset(m_pbBadImgs, 0, sizeof(bool) * m_iNumFrms);
	//-----------------
	if(!mMapRawIdxs())
	{	printf("GPU %d: warning, tilt series is inconsistent with "
		   "bad image list, skip large shift detection.\n\n",
		   m_iNthGpu);
		mClean();
		return;
	}
	//-----------------
	int iNumBads = mFlagImages();
	if(iNumBads <= 0)
	{	printf("GPU %d: no high-tilt images with large shifts.\n\n",
		   m_iNthGpu);
		mClean();
		return;
	}
	//-----------------
	mRemoveImages();
	printf("GPU %d: %d high-tilt images with large shifts removed, "
	   "%d images left.\n\n", m_iNthGpu, iNumBads,
	   pAlnParam->m_iNumFrames);
	mClean();
}

//--------------------------------------------------------------------
// 1. The current tilt series is the raw series with all images in
//    CBadImages removed, in the same (tilt) order. The k-th current
//    frame is therefore the k-th raw frame not flagged as bad.
// 2. Section indices are compared to guard against a mismatch.
//--------------------------------------------------------------------
bool CDetectLargeShifts::mMapRawIdxs(void)
{
	MD::CTsPackage* pPackage = MD::CTsPackage::GetInstance(m_iNthGpu);
	MD::CTiltSeries* pTiltSeries = pPackage->GetSeries(0);
	if(pTiltSeries->m_aiStkSize[2] != m_iNumFrms) return false;
	//-----------------
	CBadImages* pBadImages = CBadImages::GetInstance(m_iNthGpu);
	int iRawFrms = pBadImages->m_aiRawStkSize[2];
	int k = 0;
	for(int i=0; i<iRawFrms; i++)
	{	if(pBadImages->IsDarkImg(i)) continue;
		if(k >= m_iNumFrms) return false;
		int iSecIdx = pBadImages->GetSecIdx(i);
		if(iSecIdx != pTiltSeries->m_piSecIndices[k]) return false;
		m_piRawIdxs[k] = i;
		k += 1;
	}
	return (k == m_iNumFrms);
}

int CDetectLargeShifts::mFlagImages(void)
{
	MD::CTsPackage* pPackage = MD::CTsPackage::GetInstance(m_iNthGpu);
	MD::CTiltSeries* pTiltSeries = pPackage->GetSeries(0);
	CAlignParam* pAlnParam = CAlignParam::GetInstance(m_iNthGpu);
	int* piSize = pTiltSeries->m_aiStkSize;
	int iMinSize = (piSize[0] < piSize[1]) ? piSize[0] : piSize[1];
	//-----------------
	int iNumBads = 0;
	float afShift[2] = {0.0f};
	for(int i=0; i<m_iNumFrms; i++)
	{	float fTilt = pAlnParam->GetTilt(i);
		if(fabs(fTilt) <= s_fMinTilt) continue;
		//----------------
		float fTol = s_fShiftFact * iMinSize; 
		pAlnParam->GetShift(i, afShift);
		float fShift = (float)sqrt(afShift[0] * afShift[0]
		   + afShift[1] * afShift[1]);
		//----------------
		if(fShift <= fTol) continue;
		m_pbBadImgs[i] = true;
		iNumBads += 1;
		printf("GPU %d: large shift at %7.2f deg: (%8.2f, %8.2f), "
		   "magnitude %8.2f, tolerance %8.2f\n", m_iNthGpu, fTilt,
		   afShift[0], afShift[1], fShift, fTol);
	}
	if(iNumBads > 0) printf("\n");
	return iNumBads;
}

//--------------------------------------------------------------------
// 1. Record the flagged images in CBadImages first, since section
//    indices are read from the tilt series before removal.
// 2. Frames are removed from the last to the first so that the
//    remaining current indices stay valid.
//--------------------------------------------------------------------
void CDetectLargeShifts::mRemoveImages(void)
{
	MD::CTsPackage* pPackage = MD::CTsPackage::GetInstance(m_iNthGpu);
	MD::CTiltSeries* pTiltSeries = pPackage->GetSeries(0);
	CBadImages* pBadImages = CBadImages::GetInstance(m_iNthGpu);
	//-----------------
	for(int i=0; i<m_iNumFrms; i++)
	{	if(!m_pbBadImgs[i]) continue;
		int iRawIdx = m_piRawIdxs[i];
		pBadImages->AddBadImg(iRawIdx,
		   pTiltSeries->m_piSecIndices[i],
		   pBadImages->GetTilt(iRawIdx));
	}
	//-----------------
	int iNumSeries = MD::CAlnSums::m_iNumSums;
	for(int s=0; s<iNumSeries; s++)
	{	MD::CTiltSeries* pSeries = pPackage->GetSeries(s);
		if(pSeries == 0L) continue;
		for(int i=m_iNumFrms-1; i>=0; i--)
		{	if(m_pbBadImgs[i]) pSeries->RemoveFrame(i);
		}
	}
	//-----------------
	CAlignParam* pAlnParam = CAlignParam::GetInstance(m_iNthGpu);
	for(int i=m_iNumFrms-1; i>=0; i--)
	{	if(m_pbBadImgs[i]) pAlnParam->RemoveFrame(i);
	}
}

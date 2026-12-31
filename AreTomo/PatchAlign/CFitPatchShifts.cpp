#include "CPatchAlignInc.h"
#include "../CAreTomoInc.h"
#include "../MrcUtil/CMrcUtilInc.h"
#include <memory.h>
#include <math.h>
#include <stdio.h>

using namespace McAreTomo::AreTomo::PatchAlign;

static float s_fD2R = 0.01745329f;

//--------------------------------------------------------------------
// 1. The measured positions of each target minus its positions
//    projected from the 3D coordinates and minus the global shifts
//    are the residual local shifts.
// 2. The matching may follow the sample at a different z height than
//    the target. The shifts induced by this difference are fitted for
//    each target and are not included in the local shifts.
//--------------------------------------------------------------------
CFitPatchShifts::CFitPatchShifts(void)
{
	m_pfMeasuredUs = 0L;
	m_pfMeasuredVs = 0L;
	m_pbOutsides = 0L;
}

CFitPatchShifts::~CFitPatchShifts(void)
{
	this->Clean();
}

void CFitPatchShifts::Clean(void)
{
	if(m_pfMeasuredUs != 0L) delete[] m_pfMeasuredUs;
	if(m_pbOutsides != 0L) delete[] m_pbOutsides;
	m_pfMeasuredUs = 0L;
	m_pfMeasuredVs = 0L;
	m_pbOutsides = 0L;
}

void CFitPatchShifts::Setup
(	MAM::CAlignParam* pFullParam,
	CPatchTargets* pPatchTargets
)
{	this->Clean();
	//------------
	m_pFullParam = pFullParam;
	m_pPatchTargets = pPatchTargets;
	m_iNumPatches = m_pPatchTargets->m_iNumTgts;
	m_iNumTilts = m_pFullParam->m_iNumFrames;
	//-----------------
	int iSize = m_iNumPatches * m_iNumTilts;
	m_pfMeasuredUs = new float[iSize * 2];
	m_pfMeasuredVs = m_pfMeasuredUs + iSize;
	m_pbOutsides = new bool[iSize];
}

void CFitPatchShifts::DoIt
(	MAM::CPatchShifts* pPatchShifts,
	MAM::CLocalAlignParam* pLocalParam
)
{	printf("Fit local motion.\n");
	m_pPatchShifts = pPatchShifts;
	m_pLocalParam = pLocalParam;
	//-----------------
	m_pPatchShifts->GetPatShifts(m_pfMeasuredUs, m_pfMeasuredVs);
	mCalcLocalShifts();
	mSetResults();
	printf("\n");
}

//--------------------------------------------------------------------
// Shifts measured on the images that do not contain the target are
// not used.
//--------------------------------------------------------------------
void CFitPatchShifts::mFindOutsides(void)
{
	for(int p=0; p<m_iNumPatches; p++)
	{	for(int t=0; t<m_iNumTilts; t++)
		{	m_pbOutsides[p * m_iNumTilts + t] =
			   !m_pPatchTargets->bInImage(p, t, m_pFullParam);
		}
	}
}

void CFitPatchShifts::mCalcLocalShifts(void)
{
	int iBytes = m_iNumTilts * m_iNumPatches * sizeof(bool);
	bool* pbBadShifts = m_pPatchShifts->m_pbBadShifts;
	mFindOutsides();
	memcpy(pbBadShifts, m_pbOutsides, iBytes);
	mCalcZs();
	for(int p=0; p<m_iNumPatches; p++)
	{	mCalcPatchLocalShifts(p);
	}
	//-----------------
	for(int iter=0; iter<10; iter++)
	{	mFindOutsides(); // targets are moved by the fitting
		memcpy(pbBadShifts, m_pbOutsides, iBytes);
		for(int t=0; t<m_iNumTilts; t++)
		{	mScreenTiltLocalShifts(t);
		}
		for(int p=0; p<m_iNumPatches; p++)
		{	mScreenPatchLocalShifts(p);
		}
		//----------------
		float fErrZ = mCalcZs();
		for(int p=0; p<m_iNumPatches; p++)
		{	mCalcPatchLocalShifts(p);
		}
		if(fErrZ < 1.0f) break;
	}
}

float CFitPatchShifts::mCalcZs(void)
{
	float fMaxErr = 0.0f;
	for(int p=0; p<m_iNumPatches; p++)
	{	float fErr = mCalcPatchZ(p);
		if(fErr > fMaxErr) fMaxErr = fErr;
	}
	return fMaxErr;
}

//--------------------------------------------------------------------
// 1. Least-squares fit of the residual shifts perpendicular to the
//    tilt axis by dX * cos(tilt) + dZ * sin(tilt), where 
//    dX = -dZ * tan(refTilt) since the position in the reference image
//    is fixed. See CPatchTargets::AddDeltaZ.
// 2. Return the change of z in pixel. The residuals are relative to
//    the current z, hence the fitted value is added to m_fDeltaZ.
//--------------------------------------------------------------------
float CFitPatchShifts::mCalcPatchZ(int iPatch)
{	
	int iOffset = iPatch * m_iNumTilts;
	bool* pbBadShifts = m_pPatchShifts->m_pbBadShifts;	
	float afUV[2] = {0.0f}, afGlobalShift[2] = {0.0f};
	double dSumB2 = 0.0, dSumTop = 0.0;
	int iRefFrm = m_pFullParam->GetRefFrame();
	double dTanRef = tan(m_pFullParam->GetTilt(iRefFrm) * s_fD2R);
	//-----------------
	for(int t=0; t<m_iNumTilts; t++)
	{	int i = iOffset + t;
		if(pbBadShifts[i]) continue;
		//----------------
		m_pPatchTargets->Project(iPatch, t, m_pFullParam, afUV);
		m_pFullParam->GetShift(t, afGlobalShift);
		float fResU = m_pfMeasuredUs[i] - afGlobalShift[0] - afUV[0];
		float fResV = m_pfMeasuredVs[i] - afGlobalShift[1] - afUV[1];
		//----------------
		double dRot = m_pFullParam->GetTiltAxis(t) * s_fD2R;
		double dTilt = m_pFullParam->GetTilt(t) * s_fD2R;
		double dB = sin(dTilt) - dTanRef * cos(dTilt);
		dSumTop += (fResU * cos(dRot) + fResV * sin(dRot)) * dB;
		dSumB2 += dB * dB;
	}
	float fChange = (float)(dSumTop / (dSumB2 + 1e-30));
	m_pPatchTargets->AddDeltaZ(iPatch, fChange, m_pFullParam);
	return (float)fabs(fChange);	
}

void CFitPatchShifts::mCalcPatchLocalShifts(int iPatch)
{
	float afUV[2] = {0.0f}, afGlobalShift[2] = {0.0f};
	for(int t=0; t<m_iNumTilts; t++)
	{	int i = iPatch * m_iNumTilts + t;
		m_pPatchTargets->Project(iPatch, t, m_pFullParam, afUV);
		m_pLocalParam->SetCoordXY(t, iPatch, afUV[0], afUV[1]);
		//----------------
		m_pFullParam->GetShift(t, afGlobalShift);
		float fSu = m_pfMeasuredUs[i] - afGlobalShift[0] - afUV[0];
		float fSv = m_pfMeasuredVs[i] - afGlobalShift[1] - afUV[1];
		m_pLocalParam->SetShift(t, iPatch, fSu, fSv);
	}
}

void CFitPatchShifts::mSetResults(void)
{
	bool* pbBadShifts = m_pPatchShifts->m_pbBadShifts;
	float afShift[2] = {0.0f};
	for(int p=0; p<m_iNumPatches; p++)
	{	CPatchTarget* pTarget = m_pPatchTargets->GetTarget(p);
		double dSum2 = 0.0;
		int iGoods = 0;
		for(int t=0; t<m_iNumTilts; t++)
		{	bool bBad = pbBadShifts[p * m_iNumTilts + t];
			m_pLocalParam->SetBad(t, p, bBad);
			if(bBad) continue;
			//---------------
			m_pLocalParam->GetShift(t, p, afShift);
			dSum2 += afShift[0] * afShift[0] + afShift[1] * afShift[1];
			iGoods += 1;
		}
		pTarget->m_iNumBads = m_iNumTilts - iGoods;
		pTarget->m_fRms = (iGoods == 0) ? 0.0f 
		   : (float)sqrt(dSum2 / iGoods);
	}
}

void CFitPatchShifts::mScreenPatchLocalShifts(int iPatch)
{
        float* pfShiftS = new float[m_iNumTilts];
        double dMean = 0.0, dStd = 0.0;
        int iCount = 0;
        for(int t=0; t<m_iNumTilts; t++)
        {       int i = t * m_iNumPatches + iPatch;
                float fSx = m_pLocalParam->m_pfShiftXs[i];
                float fSy = m_pLocalParam->m_pfShiftYs[i];
                pfShiftS[t] = (float)sqrtf(fSx * fSx + fSy * fSy);
                //------------------------------------------------
                if(fabs(m_pFullParam->GetTilt(t)) > 30.5f) continue;
                dMean += pfShiftS[t];
                dStd += (pfShiftS[t] * pfShiftS[t]);
                iCount += 1;
        }
        if(iCount == 0) iCount = 1;
        dMean /= iCount;
        dStd = dStd / iCount - dMean * dMean;
        if(dStd < 0) dStd = 0;
        else dStd = sqrtf(dStd);
        float fTol = (float)(dMean + 4 * dStd);
        if(fTol < 50) fTol = 50.0f;
        else if(fTol > 200) fTol = 200.0f;
        //--------------------------------
        for(int t=0; t<m_iNumTilts; t++)
        {       if(pfShiftS[t] < fTol) continue;
                int j = iPatch * m_iNumTilts + t;
                m_pPatchShifts->m_pbBadShifts[j] = true;
                //---------------------------------------
                int i = t * m_iNumPatches + iPatch;
		/*
                printf("bad: %3d  %4d  %8.2f  %8.2f  %8.2f  %8.2f\n",
                   iPatch, t, m_pLocalParam->m_pfShiftXs[i],
                   m_pLocalParam->m_pfShiftYs[i], pfShiftS[t], fTol);
		*/
        }
        delete[] pfShiftS;
}


void CFitPatchShifts::mScreenTiltLocalShifts(int iTilt)
{
	int iOffset = iTilt * m_iNumPatches;
	double dSum1 = 0.0, dSum2 = 0.0;
	//------------------------------
	for(int p=0; p<m_iNumPatches; p++)
	{	int i = iOffset + p;
		float fSx = m_pLocalParam->m_pfShiftXs[i];
		float fSy = m_pLocalParam->m_pfShiftYs[i];
		float fS2 = fSx * fSx + fSy * fSy;
		dSum1 += sqrtf(fS2);
		dSum2 += fS2;
	}
	float fMean = (float)(dSum1 / m_iNumPatches);
	float fStd = (float)(dSum2 / m_iNumPatches - fMean * fMean);
	if(fStd <= 0) fStd = 0.0;
	else fStd = (float)sqrtf(fStd);
	//-----------------------------
	float fTol = fMean + 4.0f * fStd;
	if(fTol < 50) fTol = 50.0f;
	else if(fTol > 200) fTol = 200.0f;
	//--------------------------------
	bool* pbBadShifts = m_pPatchShifts->m_pbBadShifts;
	//------------------------------------------------
	for(int p=0; p<m_iNumPatches; p++)
	{	int i = iOffset + p;
		float fSx = m_pLocalParam->m_pfShiftXs[i];
		float fSy = m_pLocalParam->m_pfShiftYs[i];
		float fS = (float)sqrtf(fSx * fSx + fSy * fSy);
		//---------------------------------------------
		int j = p * m_iNumTilts + iTilt;
		if(fS > fTol) pbBadShifts[j] = true;
	}
}


#include "CFeatAlignInc.h"
#include "../MrcUtil/CMrcUtilInc.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <algorithm>

using namespace McAreTomo::AreTomo::FeatAlign;

static float sCalcRms(std::vector<float>& aVals, int iSkip)
{
	double dSum = 0.0;
	int iCount = 0;
	for(int i=0; i<(int)aVals.size(); i++)
	{	if(i == iSkip) continue;
		dSum += (double)aVals[i] * aVals[i];
		iCount += 1;
	}
	if(iCount == 0) return 0.0f;
	return (float)sqrt(dSum / iCount);
}

CRefineTilts::CRefineTilts(void)
{
	m_pGeom = 0L;
	m_iNthGpu = 0;
	m_fTrend = 0.0f;
	m_fSelfPart = 0.0f;
	m_iRounds = 0;
	m_iAtLimit = 0;
	m_iReordered = 0;
	m_fGain = 0.0f;
	m_bGood = false;
	memset(m_afScores, 0, sizeof(m_afScores));
}

CRefineTilts::~CRefineTilts(void)
{
}

//--------------------------------------------------------------------
// 1. Find the tilt angles that maximize the sum of the standard
//    deviations (sigma) of the 3D density in the boxes of all targets.
// 2. Return true if the corrections pass all checks. CAlignParam is
//    not changed here.
//--------------------------------------------------------------------
bool CRefineTilts::DoIt
(	int iNthGpu, 
	CFeatGeom* pGeom,
	std::vector<CFeature3D>& aFeatures, 
	MD::CTiltSeries* pAlnSeries
)
{	m_iNthGpu = iNthGpu;
	m_pGeom = pGeom;
	m_bGood = false;
	m_iNumTilts = pAlnSeries->m_aiStkSize[2];
	m_iNumTargets = aFeatures.size();
	m_iRefTilt = pGeom->m_iRefFrm;
	if(m_iNumTargets < RefineParam::iMinTargets || m_iNumTilts < 5)
	{	printf("Warning (GPU %d): too few 3D features or tilts, "
		   "tilt angles are not refined.\n\n", m_iNthGpu);
		return false;
	}
	//-----------------
	MAM::CAlignParam* pAlnParam = MAM::CAlignParam::GetInstance(m_iNthGpu);
	m_aTilts.resize(m_iNumTilts);
	for(int t=0; t<m_iNumTilts; t++)
	{	m_aTilts[t] = pAlnParam->GetTilt(t);
	}
	m_aCorrs.assign(m_iNumTilts, 0.0f);
	m_aMeas.assign(m_iNumTilts, 0.0f);
	m_aVars.assign(m_iNumTilts, 0.0f);
	m_aHalfErrs.assign(m_iNumTilts, 0.0f);
	m_aShifts.assign(m_iNumTilts * 2, 0.0f);
	//-----------------
	if(!mSetup(aFeatures, pAlnSeries))
	{	printf("Warning (GPU %d): not enough GPU memory, tilt "
		   "angles are not refined.\n\n", m_iNthGpu);
		return false;
	}
	//-----------------
	mBuildBoxes();
	m_afScores[0] = mCalcScore();
	mAssignHalves();
	mCalcSelfPart();
	printf("GPU %d: refine tilt angles using %d 3D features\n", 
	   m_iNthGpu, m_iNumTargets);
	for(m_iRounds=1; m_iRounds<=RefineParam::iMaxRounds; m_iRounds++)
	{	float fChange = mDoRound();
		mBuildBoxes();
		printf("  round %d: score %.3f, max angle change %.2f deg\n",
		   m_iRounds, mCalcScore(), fChange);
		if(fChange < RefineParam::fTolerance) break;
	}
	m_iRounds = std::min(m_iRounds, RefineParam::iMaxRounds);
	//-----------------
	// The trend can bring corrections out of limits.
	mRemoveTrend();
	int iMoved = CTiltPrior::Limit(m_aTilts, m_aVars, m_iRefTilt, m_aCorrs);
	m_iReordered = std::max(m_iReordered, iMoved);
	mBuildBoxes();
	mRefineShifts();
	mBuildBoxes();
	m_afScores[1] = mCalcScore();
	m_aGSigma.Clean();
	//-----------------
	m_bGood = mCheckResults();
	mSaveCsv();
	return m_bGood;
}

//--------------------------------------------------------------------
// Refined angles and shifts are given to CAlignParam.
//--------------------------------------------------------------------
void CRefineTilts::Apply(void)
{
	MAM::CAlignParam* pAlnParam = MAM::CAlignParam::GetInstance(m_iNthGpu);
	for(int t=0; t<m_iNumTilts; t++)
	{	pAlnParam->SetTilt(t, m_aTilts[t] + m_aCorrs[t]);
		//----------------
		float afShift[2] = {0.0f}, afRawShift[2] = {0.0f};
		afShift[0] = m_aShifts[2 * t] * m_pGeom->m_afBinning[0];
		afShift[1] = m_aShifts[2 * t + 1] * m_pGeom->m_afBinning[1];
		MAM::CAlignParam::RotShift(afShift, 
		   pAlnParam->GetTiltAxis(t), afRawShift);
		pAlnParam->AddShift(t, afRawShift);
	}
}

bool CRefineTilts::mSetup
(	std::vector<CFeature3D>& aFeatures,
	MD::CTiltSeries* pAlnSeries
)
{	std::vector<float> aTargets(m_iNumTargets * 3);
	for(int i=0; i<m_iNumTargets; i++)
	{	for(int k=0; k<3; k++)
		{	aTargets[3 * i + k] = aFeatures[i].m_afCent[k] 
			   / m_pGeom->m_afBinning[k];
		}
	}
	//-----------------------------------------------
	// Voxels between two samples in the boxes. The
	// spacing suits the resolution of the band-pass.
	//-----------------------------------------------
	float fPixSize = m_pGeom->m_fVolPixSize;
	int iStep = std::max((int)(RefineParam::fBoxStep / fPixSize), 1);
	int iHalf = (int)(FeatParam::fBoxSize * 0.5f / fPixSize / iStep + 0.5f);
	iHalf = std::max(iHalf, 3);
	//-----------------
	m_iAngs = 2 * (int)(RefineParam::fMaxCorr 
	   / RefineParam::fAngStep + 0.5f) + 1;
	m_iMaxShift = (int)(RefineParam::fMaxShift / fPixSize + 0.5f);
	m_iMaxShift = std::max(m_iMaxShift, 1);
	m_iShifts = 2 * m_iMaxShift + 1;
	int iMaxCands = m_iAngs * m_iShifts * m_iShifts;
	bool bOk = m_aGSigma.Setup(pAlnSeries->m_aiStkSize, aTargets.data(),
	   m_iNumTargets, iHalf, iStep, iMaxCands);
	if(!bOk) return false;
	//-----------------
	for(int t=0; t<m_iNumTilts; t++)
	{	m_aGSigma.SetImage(t, (float*)pAlnSeries->GetFrame(t),
		   FeatParam::fMinRes / fPixSize, FeatParam::fMaxRes / fPixSize);
	}
	return true;
}

void CRefineTilts::mBuildBoxes(void)
{
	m_aGSigma.ClearBoxes();
	for(int t=0; t<m_iNumTilts; t++)
	{	m_aGSigma.AddProj(t, m_aTilts[t] + m_aCorrs[t], 
		   &m_aShifts[2 * t], 1.0f);
	}
}

float CRefineTilts::mCalcScore(void)
{
	float afCand[3] = {0.0f};
	m_aSigmas.resize(m_iNumTargets);
	m_aGSigma.Scan(0, afCand, 1, 1.0f, 0.0f, m_aSigmas.data());
	double dSum = 0.0;
	for(int i=0; i<m_iNumTargets; i++) dSum += m_aSigmas[i];
	return (float)dSum;
}

//--------------------------------------------------------------------
// Divide the targets into two halves of similar strength in the order
// of A, B, B, A, ... after sorting by sigma.
//--------------------------------------------------------------------
void CRefineTilts::mAssignHalves(void)
{
	std::vector<std::pair<float, int>> aSorted(m_iNumTargets);
	for(int i=0; i<m_iNumTargets; i++)
	{	aSorted[i] = std::make_pair(-m_aSigmas[i], i);
	}
	std::sort(aSorted.begin(), aSorted.end());
	m_aHalves.assign(m_iNumTargets, 0);
	for(int i=0; i<m_iNumTargets; i++)
	{	int k = i % 4;
		m_aHalves[aSorted[i].second] = (k == 1 || k == 2) ? 1 : 0;
	}
}

//--------------------------------------------------------------------
// Median fraction of the variance from each image matching itself. It
// tells nothing about the tilt angles. m_aSigmas must be up to date.
//--------------------------------------------------------------------
void CRefineTilts::mCalcSelfPart(void)
{
	std::vector<float> aSums(m_iNumTargets, 0.0f), aVals(m_iNumTargets);
	for(int t=0; t<m_iNumTilts; t++)
	{	float afCand[] = {m_aTilts[t] + m_aCorrs[t],
		   m_aShifts[2 * t], m_aShifts[2 * t + 1]};
		m_aGSigma.Scan(t, afCand, 1, 0.0f, 1.0f, aVals.data());
		for(int i=0; i<m_iNumTargets; i++)
		{	aSums[i] += (aVals[i] * aVals[i]);
		}
	}
	for(int i=0; i<m_iNumTargets; i++)
	{	aSums[i] /= (m_aSigmas[i] * m_aSigmas[i] + 1e-20f);
	}
	int iHalf = m_iNumTargets / 2;
	std::nth_element(aSums.begin(), aSums.begin() + iHalf, aSums.end());
	m_fSelfPart = aSums[iHalf];
}

//--------------------------------------------------------------------
// 1. Measure the correction of each tilt while the others are fixed,
//    combine them with the prior, and update all tilts together.
// 2. The corrections are kept within the limit and the tilts in order.
//    The shifts are those that belong to the resulting angles, not to
//    the measured ones, since a wrong angle can be offset by a shift.
// 3. Return the largest change of angles.
//--------------------------------------------------------------------
float CRefineTilts::mDoRound(void)
{
	std::vector<float> aAngShifts(m_iNumTilts * m_iAngs * 2, 0.0f);
	m_iAtLimit = 0;
	for(int t=0; t<m_iNumTilts; t++)
	{	mScanTilt(t, t != m_iRefTilt, &m_aMeas[t], &m_aVars[t],
		   &m_aHalfErrs[t], &aAngShifts[t * m_iAngs * 2]);
		if(fabsf(m_aMeas[t]) > RefineParam::fMaxCorr - 0.001f)
		{	m_iAtLimit += 1;
		}
	}
	//-----------------
	std::vector<float> aResults, aOldCorrs(m_aCorrs);
	m_aPrior.DoIt(m_aTilts, m_aMeas, m_aVars, m_iRefTilt, aResults);
	for(int t=0; t<m_iNumTilts; t++)
	{	m_aCorrs[t] += 0.8f * (aResults[t] - m_aCorrs[t]);
	}
	m_iReordered = CTiltPrior::Limit(m_aTilts, m_aVars, 
	   m_iRefTilt, m_aCorrs);
	//-----------------
	float fMax = 0.0f;
	for(int t=0; t<m_iNumTilts; t++)
	{	fMax = fmaxf(fMax, fabsf(m_aCorrs[t] - aOldCorrs[t]));
		if(t == m_iRefTilt) continue;
		int a = (int)floorf(m_aCorrs[t] / RefineParam::fAngStep + 0.5f);
		a = std::min(std::max(a + m_iAngs / 2, 0), m_iAngs - 1);
		float* pfNew = &aAngShifts[(t * m_iAngs + a) * 2];
		for(int k=0; k<2; k++)
		{	float* pfShift = &m_aShifts[2 * t + k];
			*pfShift += 0.7f * (pfNew[k] - *pfShift);
		}
	}
	return fMax;
}

//--------------------------------------------------------------------
// 1. bScanAngle: scan the corrections within +/-fMaxCorr of the angle
//    before refinement. If false, use the current correction only.
// 2. The shifts are searched around the current ones. Their totals
//    are kept within +/-fMaxShift.
// 3. pfCorr: the best total correction in degree.
// 4. pfVar: variance of the angle estimated from the disagreement
//    among targets.
// 5. pfHalfErr: half of the difference between the best angles of the
//    two halves of targets.
// 6. pfShifts: the best total x and y shifts (voxel) at each angle.
//--------------------------------------------------------------------
void CRefineTilts::mScanTilt
(	int iTilt, 
	bool bScanAngle, 
	float* pfCorr,
	float* pfVar, 
	float* pfHalfErr,
	float* pfShifts
)
{	int iAngs = bScanAngle ? m_iAngs : 1;
	int iOff = m_iShifts * m_iShifts;
	int iCands = iAngs * iOff;
	float fTilt = m_aTilts[iTilt] + m_aCorrs[iTilt];
	float* pfShift = &m_aShifts[2 * iTilt];
	float fLimit = RefineParam::fMaxShift / m_pGeom->m_fVolPixSize;
	std::vector<float> aCands(iCands * 3), aCorrs(iAngs);
	for(int a=0; a<iAngs; a++)
	{	aCorrs[a] = bScanAngle ? (a - iAngs / 2) 
		   * RefineParam::fAngStep : m_aCorrs[iTilt];
	}
	for(int i=0; i<iCands; i++)
	{	int x = (i / m_iShifts) % m_iShifts, y = i % m_iShifts;
		float fX = pfShift[0] + x - m_iMaxShift;
		float fY = pfShift[1] + y - m_iMaxShift;
		aCands[3 * i] = m_aTilts[iTilt] + aCorrs[i / iOff];
		aCands[3 * i + 1] = fminf(fmaxf(fX, -fLimit), fLimit);
		aCands[3 * i + 2] = fminf(fmaxf(fY, -fLimit), fLimit);
	}
	//-----------------
	std::vector<float> aSigmas(iCands * m_iNumTargets);
	m_aGSigma.AddProj(iTilt, fTilt, pfShift, -1.0f);
	m_aGSigma.Scan(iTilt, aCands.data(), iCands, 1.0f, 1.0f, 
	   aSigmas.data());
	m_aGSigma.AddProj(iTilt, fTilt, pfShift, 1.0f);
	//-----------------
	std::vector<double> aSums[2];
	for(int h=0; h<2; h++) aSums[h].assign(iCands, 0.0);
	for(int i=0; i<iCands; i++)
	{	float* pfS = &aSigmas[i * m_iNumTargets];
		for(int k=0; k<m_iNumTargets; k++)
		{	aSums[m_aHalves[k]][i] += pfS[k];
		}
	}
	float afHalf[2] = {0.0f};
	for(int h=0; h<2; h++)
	{	int iPeak = mFindPeak(aSums[h], &afHalf[h]);
		afHalf[h] += aCorrs[iPeak / iOff];
	}
	*pfHalfErr = 0.5f * fabsf(afHalf[0] - afHalf[1]);
	//-----------------
	for(int i=0; i<iCands; i++) aSums[0][i] += aSums[1][i];
	for(int a=0; a<iAngs; a++)
	{	std::vector<double>::iterator it = aSums[0].begin() + a * iOff;
		int i = std::max_element(it, it + iOff) - aSums[0].begin();
		pfShifts[2 * a] = aCands[3 * i + 1];
		pfShifts[2 * a + 1] = aCands[3 * i + 2];
	}
	float fFrac = 0.0f;
	int iBest = mFindPeak(aSums[0], &fFrac);
	*pfCorr = aCorrs[iBest / iOff] + fFrac;
	//-----------------
	*pfVar = 1e-6f;
	if(!bScanAngle) return;
	*pfVar = 4.0f; // peak is at the end of the search range
	if(iBest < iOff || iBest >= iCands - iOff) return;
	//-----------------------------------------------
	// The slopes of individual targets add up to zero
	// at the peak. Their spread and the curvature of
	// the total score give the variance.
	//-----------------------------------------------
	float fStep = RefineParam::fAngStep, fF = fFrac / fStep;
	double dCurv = aSums[0][iBest - iOff] - 2 * aSums[0][iBest] 
	   + aSums[0][iBest + iOff];
	double dSum = 0.0;
	for(int k=0; k<m_iNumTargets; k++)
	{	float f0 = aSigmas[(iBest - iOff) * m_iNumTargets + k];
		float f1 = aSigmas[iBest * m_iNumTargets + k];
		float f2 = aSigmas[(iBest + iOff) * m_iNumTargets + k];
		double dSlope = 0.5 * (f2 - f0) + fF * (f0 - 2 * f1 + f2);
		dSum += dSlope * dSlope;
	}
	double dVar = dSum / (dCurv * dCurv + 1e-30) * fStep * fStep;
	*pfVar = (float)fmin(fmax(dVar, 0.0025), 16.0);
}

//--------------------------------------------------------------------
// Return the index of the highest score. pfFrac: distance in degree
// from its angle to the peak of the parabola along the angle.
//--------------------------------------------------------------------
int CRefineTilts::mFindPeak(std::vector<double>& aScores, float* pfFrac)
{
	int iPeak = std::max_element(aScores.begin(), aScores.end())
	   - aScores.begin();
	*pfFrac = 0.0f;
	int iOff = m_iShifts * m_iShifts;
	if(iPeak < iOff || iPeak >= (int)aScores.size() - iOff) return iPeak;
	double d0 = aScores[iPeak - iOff], d1 = aScores[iPeak];
	double d2 = aScores[iPeak + iOff];
	double dCurv = d0 - 2 * d1 + d2;
	if(dCurv < 0) *pfFrac = (float)(0.5 * (d0 - d2) / dCurv
	   * RefineParam::fAngStep);
	return iPeak;
}

//--------------------------------------------------------------------
// The score hardly changes when the corrections vary linearly with
// the tilt angle, since a change of target heights has a similar
// effect. The linear part is hence reported but not applied.
//--------------------------------------------------------------------
void CRefineTilts::mRemoveTrend(void)
{
	double dX = 0, dY = 0, dXX = 0, dXY = 0;
	for(int t=0; t<m_iNumTilts; t++)
	{	dX += m_aTilts[t];
		dY += m_aCorrs[t];
		dXX += m_aTilts[t] * m_aTilts[t];
		dXY += m_aTilts[t] * m_aCorrs[t];
	}
	double dDet = m_iNumTilts * dXX - dX * dX;
	if(dDet <= 0) return;
	m_fTrend = (float)((m_iNumTilts * dXY - dX * dY) / dDet);
	for(int t=0; t<m_iNumTilts; t++)
	{	m_aCorrs[t] -= m_fTrend * (m_aTilts[t] - m_aTilts[m_iRefTilt]);
	}
}

void CRefineTilts::mRefineShifts(void)
{
	std::vector<float> aNewShifts(m_aShifts);
	for(int t=0; t<m_iNumTilts; t++)
	{	if(t == m_iRefTilt) continue;
		float fCorr = 0.0f, fVar = 0.0f, fHalfErr = 0.0f;
		mScanTilt(t, false, &fCorr, &fVar, &fHalfErr, 
		   &aNewShifts[2 * t]);
	}
	m_aShifts.swap(aNewShifts);
}

bool CRefineTilts::mCheckResults(void)
{
	float fMax = 0.0f;
	for(int t=0; t<m_iNumTilts; t++)
	{	fMax = fmaxf(fMax, fabsf(m_aCorrs[t]));
	}
	float fRms = sCalcRms(m_aCorrs, m_iRefTilt);
	float fHalfErr = sCalcRms(m_aHalfErrs, m_iRefTilt);
	if(m_afScores[0] > 0) m_fGain = m_afScores[1] / m_afScores[0] - 1.0f;
	else m_fGain = 0.0f;
	printf("GPU %d: tilt angle corrections: rms %.2f, max %.2f deg\n"
	   "  difference between two halves of features: %.2f deg\n"
	   "  score: %.3f before, %.3f after, gain %.2f%%\n"
	   "  tilts measured at the limit of %.1f deg: %d\n"
	   "  tilts moved to keep their order: %d\n"
	   "  smooth %.2f deg over %.0f deg, independent %.2f deg\n"
	   "  linear trend, not applied: %.3f deg per 10 deg tilt\n", 
	   m_iNthGpu, fRms, fMax, fHalfErr, m_afScores[0], m_afScores[1],
	   m_fGain * 100.0f, RefineParam::fMaxCorr, m_iAtLimit, m_iReordered,
	   m_aPrior.m_fSmooth, m_aPrior.m_fRange, m_aPrior.m_fIndep, 
	   m_fTrend * 10.0f);
	//-----------------
	if(fRms <= fHalfErr)
	{	printf("  Warning: corrections are within their uncertainty.\n");
	}
	//-----------------
	bool bAccept = (m_fGain >= RefineParam::fMinGain);
	if(bAccept) strcpy(m_acResult, "accepted");
	else sprintf(m_acResult, "rejected, score gain is below %.2f%%",
	   RefineParam::fMinGain * 100.0f);
	printf("  corrections are %s\n\n", m_acResult);
	return bAccept;
}

void CRefineTilts::mSaveCsv(void)
{
	CInput* pInput = CInput::GetInstance();
	CAtInput* pAtInput = CAtInput::GetInstance();
	MD::CTsPackage* pTsPkg = MD::CTsPackage::GetInstance(m_iNthGpu);
	char acFile[512] = {'\0'};
	strcpy(acFile, pInput->m_acOutDir);
	strcat(acFile, pTsPkg->m_acMrcMain);
	strcat(acFile, "_TiltRefine.csv");
	FILE* pFile = fopen(acFile, "wt");
	if(pFile == 0L)
	{	printf("Warning: unable to open %s\n\n", acFile);
		return;
	}
	//-----------------
	bool bApplied = m_bGood && pAtInput->m_iRefineTilt > 2;
	fprintf(pFile, "# Result = %s\n", m_acResult);
	fprintf(pFile, "# Applied = %d\n", bApplied ? 1 : 0);
	fprintf(pFile, "# NumFeatures = %d\n", m_iNumTargets);
	fprintf(pFile, "# Rounds = %d\n", m_iRounds);
	fprintf(pFile, "# Score = %.3f %.3f (sum of sigmas, before and "
	   "after)\n", m_afScores[0], m_afScores[1]);
	fprintf(pFile, "# Gain = %.3f (percent, accepted if at least %.3f)\n",
	   m_fGain * 100.0f, RefineParam::fMinGain * 100.0f);
	fprintf(pFile, "# Limits = %.1f %.1f %.1f (correction and min "
	   "distance of adjacent tilts in degree, shift in A)\n",
	   RefineParam::fMaxCorr, RefineParam::fMinGap, 
	   RefineParam::fMaxShift);
	fprintf(pFile, "# AtLimit = %d (tilts measured at the limit of "
	   "correction)\n", m_iAtLimit);
	fprintf(pFile, "# Reordered = %d (tilts moved to keep the order of "
	   "tilt angles)\n", m_iReordered);
	fprintf(pFile, "# SelfPart = %.2f (fraction of variance from images "
	   "matching themselves)\n", m_fSelfPart);
	fprintf(pFile, "# Prior = %.2f %.1f %.2f (smooth part, its range, "
	   "independent part, degree)\n", m_aPrior.m_fSmooth,
	   m_aPrior.m_fRange, m_aPrior.m_fIndep);
	fprintf(pFile, "# Trend = %.5f (degree per degree of tilt, not "
	   "included in Correction)\n", m_fTrend);
	fprintf(pFile, "# Measured: before the prior and with the trend. "
	   "Sigma: its uncertainty\n");
	fprintf(pFile, "# HalfError: half of the difference between two "
	   "halves of features\n");
	fprintf(pFile, "# ShiftX ShiftY: raw pixel, x is perpendicular to "
	   "the tilt axis\n");
	fprintf(pFile, "Section,Tilt,Correction,NewTilt,Measured,Sigma,"
	   "HalfError,ShiftX,ShiftY\n");
	//-----------------
	MAM::CAlignParam* pAlnParam = MAM::CAlignParam::GetInstance(m_iNthGpu);
	for(int t=0; t<m_iNumTilts; t++)
	{	fprintf(pFile, "%d,%.2f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f\n",
		   pAlnParam->GetSecIndex(t), m_aTilts[t], m_aCorrs[t],
		   m_aTilts[t] + m_aCorrs[t], m_aMeas[t], sqrtf(m_aVars[t]),
		   m_aHalfErrs[t], 
		   m_aShifts[2 * t] * m_pGeom->m_afBinning[0],
		   m_aShifts[2 * t + 1] * m_pGeom->m_afBinning[1]);
	}
	fclose(pFile);
	printf("GPU %d: tilt refinement saved: %s\n\n", m_iNthGpu, acFile);
}

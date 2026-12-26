#include "CFeatAlignInc.h"
#include <math.h>
#include <algorithm>

using namespace McAreTomo::AreTomo::FeatAlign;

CTiltPrior::CTiltPrior(void)
{
	m_fSmooth = 0.0f;
	m_fRange = 0.0f;
	m_fIndep = 0.0f;
}

CTiltPrior::~CTiltPrior(void)
{
}

//--------------------------------------------------------------------
// 1. Covariance of the corrections of two tilts:
//    S^2 * exp(-(difference of tilt angles)^2 / (2 * L^2)), plus R^2
//    if it is the same tilt. S, L: size and range of the smooth part.
//    R: size of the part that is independent for each image. Without
//    R real errors of single images would be smoothed out.
// 2. S, L, R are those that maximize the marginal likelihood of the
//    measured corrections given their variances.
// 3. The correction is zero at the reference tilt.
//--------------------------------------------------------------------
void CTiltPrior::DoIt
(	std::vector<float>& aTilts, 
	std::vector<float>& aMeasured,
	std::vector<float>& aVars, 
	int iRefTilt,
	std::vector<float>& aResults
)
{	m_aTilts.clear();
	m_aMeas.clear();
	m_aVars.clear();
	m_dRefTilt = aTilts[iRefTilt];
	for(int i=0; i<(int)aTilts.size(); i++)
	{	if(i == iRefTilt) continue;
		m_aTilts.push_back(aTilts[i]);
		m_aMeas.push_back(aMeasured[i]);
		m_aVars.push_back(aVars[i]);
	}
	aResults.assign(aTilts.size(), 0.0f);
	int iDim = m_aTilts.size();
	if(iDim == 0) return;
	//-----------------
	float afS[] = {0.01f, 0.25f, 0.5f, 1.0f, 2.0f, 3.0f};
	float afL[] = {6.0f, 10.0f, 15.0f, 25.0f, 40.0f};
	float afR[] = {0.0f, 0.1f, 0.25f, 0.5f, 1.0f, 1.5f};
	double dBest = -1e30;
	std::vector<double> aChol, aWeights;
	for(int s=0; s<6; s++)
	{	for(int l=0; l<5; l++)
		{	for(int r=0; r<6; r++)
			{	double dLike = mCalcLikelihood(afS[s], afL[l], 
				   afR[r], aWeights);
				if(dLike <= dBest + 1e-6) continue;
				dBest = dLike;
				m_fSmooth = afS[s];
				m_fRange = afL[l];
				m_fIndep = afR[r];
			}
		}
	}
	//-----------------
	mCalcLikelihood(m_fSmooth, m_fRange, m_fIndep, aWeights);
	int j = 0;
	for(int i=0; i<(int)aTilts.size(); i++)
	{	if(i == iRefTilt) continue;
		double dSum = 0.0;
		for(int k=0; k<iDim; k++)
		{	dSum += mCalcCov(j, k, m_fSmooth, m_fRange, 
			   m_fIndep) * aWeights[k];
		}
		aResults[i] = (float)dSum;
		j += 1;
	}
}

//--------------------------------------------------------------------
// 1. Keep the tilts in the order they were collected and at least
//    fMinGap apart, since a higher tilt needs additional rotation of
//    the stage. Tilts out of order are moved to their average weighted
//    by 1 / variance (isotonic regression), done separately on the two
//    sides of the reference tilt, which is not corrected.
// 2. Keep the corrections within +/-fMaxCorr. This does not change the
//    order.
// 3. Return the number of tilts moved because of the order.
//--------------------------------------------------------------------
int CTiltPrior::Limit
(	std::vector<float>& aTilts,
	std::vector<float>& aVars,
	int iRefTilt,
	std::vector<float>& aCorrs
)
{	int n = aTilts.size(), iRef = 0;
	std::vector<std::pair<float, int> > aOrder(n);
	for(int i=0; i<n; i++) aOrder[i] = std::make_pair(aTilts[i], i);
	std::sort(aOrder.begin(), aOrder.end());
	//-----------------------------------------------
	// Subtract the accumulated min distances. Then
	// the angles only need to be non-decreasing.
	//-----------------------------------------------
	std::vector<double> aBase(n), aAngs(n);
	double dGaps = 0.0;
	for(int i=0; i<n; i++)
	{	int t = aOrder[i].second;
		if(t == iRefTilt) iRef = i;
		if(i > 0) dGaps += fmin((double)RefineParam::fMinGap, 
		   (double)aTilts[t] - aTilts[aOrder[i-1].second]);
		aBase[i] = aTilts[t] - dGaps;
		aAngs[i] = aBase[i] + aCorrs[t];
	}
	aAngs[iRef] = aBase[iRef];
	//-----------------
	for(int s=0; s<2; s++)
	{	int iStart = (s == 0) ? 0 : iRef + 1;
		int iEnd = (s == 0) ? iRef : n;
		std::vector<double> aMeans, aWeights;
		std::vector<int> aSizes;
		for(int i=iStart; i<iEnd; i++)
		{	double dVar = aVars[aOrder[i].second];
			aMeans.push_back(aAngs[i]);
			aWeights.push_back(1.0 / fmax(dVar, 1e-6));
			aSizes.push_back(1);
			for(int k=aMeans.size()-1; k>0; k--)
			{	if(aMeans[k-1] <= aMeans[k]) break;
				double dW = aWeights[k-1] + aWeights[k];
				aMeans[k-1] = (aMeans[k-1] * aWeights[k-1] 
				   + aMeans[k] * aWeights[k]) / dW;
				aWeights[k-1] = dW;
				aSizes[k-1] += aSizes[k];
				aMeans.pop_back();
				aWeights.pop_back();
				aSizes.pop_back();
			}
		}
		int i = iStart;
		for(int k=0; k<(int)aMeans.size(); k++)
		{	double dAng = (s == 0) ? fmin(aMeans[k], aAngs[iRef])
			   : fmax(aMeans[k], aAngs[iRef]);
			for(int j=0; j<aSizes[k]; j++) aAngs[i++] = dAng;
		}
	}
	//-----------------
	int iMoved = 0;
	for(int i=0; i<n; i++)
	{	int t = aOrder[i].second;
		float fCorr = (float)(aAngs[i] - aBase[i]);
		if(t != iRefTilt && fabsf(fCorr - aCorrs[t]) > 0.001f) iMoved += 1;
		aCorrs[t] = fminf(fmaxf(fCorr, -RefineParam::fMaxCorr), 
		   RefineParam::fMaxCorr);
	}
	return iMoved;
}

//--------------------------------------------------------------------
// Covariance under the condition of no correction at the reference.
//--------------------------------------------------------------------
double CTiltPrior::mCalcCov
(	int i, 
	int j, 
	double dS, 
	double dL, 
	double dR
)
{	double dS2 = dS * dS, dR2 = dR * dR, dW = 0.5 / (dL * dL);
	double dIJ = m_aTilts[i] - m_aTilts[j];
	double dI = m_aTilts[i] - m_dRefTilt;
	double dJ = m_aTilts[j] - m_dRefTilt;
	double dCov = dS2 * exp(-dIJ * dIJ * dW);
	if(i == j) dCov += dR2;
	dCov -= (dS2 * exp(-dI * dI * dW)) * (dS2 * exp(-dJ * dJ * dW))
	   / (dS2 + dR2);
	return dCov;
}

//--------------------------------------------------------------------
// Return the log likelihood. aWeights = inverse(K + V) * measured,
// solved by Cholesky decomposition.
//--------------------------------------------------------------------
double CTiltPrior::mCalcLikelihood
(	double dS, 
	double dL, 
	double dR,
	std::vector<double>& aWeights
)
{	int n = m_aTilts.size();
	std::vector<double> aL(n * n, 0.0);
	double dLogDet = 0.0;
	for(int i=0; i<n; i++)
	{	for(int j=0; j<=i; j++)
		{	double dSum = mCalcCov(i, j, dS, dL, dR);
			if(i == j) dSum += m_aVars[i];
			for(int k=0; k<j; k++)
			{	dSum -= aL[i * n + k] * aL[j * n + k];
			}
			if(i != j) aL[i * n + j] = dSum / aL[j * n + j];
			else
			{	if(dSum <= 0) return -1e30;
				aL[i * n + i] = sqrt(dSum);
				dLogDet += log(dSum);
			}
		}
	}
	//-----------------
	std::vector<double> aY(n, 0.0);
	double dChi2 = 0.0;
	for(int i=0; i<n; i++)
	{	double dSum = m_aMeas[i];
		for(int k=0; k<i; k++) dSum -= aL[i * n + k] * aY[k];
		aY[i] = dSum / aL[i * n + i];
		dChi2 += aY[i] * aY[i];
	}
	aWeights.assign(n, 0.0);
	for(int i=n-1; i>=0; i--)
	{	double dSum = aY[i];
		for(int k=i+1; k<n; k++) dSum -= aL[k * n + i] * aWeights[k];
		aWeights[i] = dSum / aL[i * n + i];
	}
	return -0.5 * (dLogDet + dChi2);
}

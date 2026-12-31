#include "CPatchAlignInc.h"
#include "../FeatAlign/CFeatAlignInc.h"
#include "../MrcUtil/CMrcUtilInc.h"
#include <memory.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

using namespace McAreTomo::AreTomo::PatchAlign;

static const float s_fD2R = 0.01745329f;

CPatchTargets* CPatchTargets::m_pInstances = 0L;
int CPatchTargets::m_iNumGpus = 0;

void CPatchTargets::CreateInstances(int iNumGpus)
{
	if(m_iNumGpus == iNumGpus) return;
	if(m_pInstances != 0L) delete[] m_pInstances;
	m_pInstances = new CPatchTargets[iNumGpus];
	for(int i=0; i<iNumGpus; i++)
	{	m_pInstances[i].m_iNthGpu = i;
	}
	m_iNumGpus = iNumGpus;
}

void CPatchTargets::DeleteInstances(void)
{
	if(m_pInstances == 0L) return;
	delete[] m_pInstances;
	m_pInstances = 0L;
	m_iNumGpus = 0;
}

CPatchTargets* CPatchTargets::GetInstance(int iNthGpu)
{
	return &m_pInstances[iNthGpu];
}

CPatchTargets::CPatchTargets(void)
{
	m_iNumTgts = 0;
	m_iNthGpu = 0;
	m_fSampleZ = 0.0f;
	for(int i=0; i<2; i++)
	{	m_aiImgSize[i] = 0;
		m_aiPatches[i] = 0;
		m_afPatSize[i] = 1.0f;
	}
}

CPatchTargets::~CPatchTargets(void)
{
	this->Clean();
}

void CPatchTargets::Clean(void)
{
	m_aFeatures.clear();
	m_aTargets.clear();
	m_iNumTgts = 0;
	m_fSampleZ = 0.0f;
}

//--------------------------------------------------------------------
// Dense features are dark, i.e. have negative densities. Others are
// not used as targets.
//--------------------------------------------------------------------
void CPatchTargets::SetFeatures
(	std::vector<FeatAlign::CFeature3D>& aFeatures,
	float fSampleZ
)
{	this->Clean();
	m_fSampleZ = fSampleZ;
	//-----------------
	for(size_t i=0; i<aFeatures.size(); i++)
	{	FeatAlign::CFeature3D& aF = aFeatures[i];
		if(aF.m_fDensity >= 0) continue;
		//----------------
		CPatchTarget aTarget;
		memset(&aTarget, 0, sizeof(aTarget));
		memcpy(aTarget.m_afCent, aF.m_afCent, sizeof(aF.m_afCent));
		aTarget.m_bFeature = true;
		aTarget.m_fDensity = aF.m_fDensity;
		aTarget.m_fScore = aF.m_fScore;
		m_aFeatures.push_back(aTarget);
	}
}

//--------------------------------------------------------------------
// 1. Each patch has one target, the best feature inside the patch or
//    the patch center if there is none.
// 2. The targets hence always cover the entire image. The local shifts
//    in an area without targets would come from targets far away.
//--------------------------------------------------------------------
void CPatchTargets::Select(void)
{	
	m_aTargets.clear();
	m_iNumTgts = 0;
	//-----------------
	CAtInput* pInput = CAtInput::GetInstance();
	int iNumPatches = pInput->GetNumPatches();
	if(iNumPatches <= 0) return;
	//-----------------
	MD::CTsPackage* pPkg = MD::CTsPackage::GetInstance(m_iNthGpu);
	MD::CTiltSeries* pTiltSeries = pPkg->GetSeries(0);
	MAM::CAlignParam* pAlignParam = 
	   MAM::CAlignParam::GetInstance(m_iNthGpu);
	m_aiImgSize[0] = pTiltSeries->m_aiStkSize[0];
	m_aiImgSize[1] = pTiltSeries->m_aiStkSize[1];
	//-----------------------------------------------
	// More patches are along the longer image side.
	//-----------------------------------------------
	int iStkAxis = (m_aiImgSize[0] > m_aiImgSize[1]) ? 1 : 2;
	int iPatAxis = (pInput->m_aiAtPatches[0] > 
	   pInput->m_aiAtPatches[1]) ? 1 : 2;
	int iSwap = (iStkAxis == iPatAxis) ? 0 : 1;
	for(int i=0; i<2; i++)
	{	m_aiPatches[i] = pInput->m_aiAtPatches[(i + iSwap) % 2];
		m_afPatSize[i] = m_aiImgSize[i] / (float)m_aiPatches[i];
	}
	//-----------------------------------------------
	// Tilt angles and shifts may have been refined
	// after the features were detected.
	//-----------------------------------------------
	int iRefFrm = pAlignParam->GetRefFrame();
	float afUV[2] = {0.0f}, afShift[2] = {0.0f};
	pAlignParam->GetShift(iRefFrm, afShift);
	for(size_t f=0; f<m_aFeatures.size(); f++)
	{	CPatchTarget& aF = m_aFeatures[f];
		float fTilt = pAlignParam->GetTilt(iRefFrm);
		float fTiltAxis = pAlignParam->GetTiltAxis(iRefFrm);
		FeatAlign::CFeatGeom::Project(aF.m_afCent, 
		   fTilt, fTiltAxis, afUV);
		for(int i=0; i<2; i++)
		{	aF.m_afRaw[i] = afUV[i] + afShift[i]
			   + m_aiImgSize[i] * 0.5f;
		}
	}
	//-----------------
	printf("# Patch alignment: 3D features used as targets\n");
	printf("# Image size: %d  %d\n", m_aiImgSize[0], m_aiImgSize[1]);
	printf("# Number of patches: %d  %d\n", m_aiPatches[0], m_aiPatches[1]);
	printf("# Patch, patch center, target in reference image, "
	   "z, density (0: no feature, patch center used)\n");
	int iNumFeatures = 0;
	for(int p=0; p<iNumPatches; p++)
	{	CPatchTarget aTarget;
		memset(&aTarget, 0, sizeof(aTarget));
		int iFeature = mFindFeature(p);
		if(iFeature >= 0) aTarget = m_aFeatures[iFeature];
		aTarget.m_iPatch = p;
		mCalcPatchCenter(p, aTarget.m_afPatCent);
		if(iFeature >= 0) iNumFeatures += 1;
		else mUseCenter(&aTarget, pAlignParam);
		m_aTargets.push_back(aTarget);
		printf("%3d %7.0f %7.0f %7.0f %7.0f %7.0f %7.2f\n", p + 1,
		   aTarget.m_afPatCent[0], aTarget.m_afPatCent[1],
		   aTarget.m_afRaw[0], aTarget.m_afRaw[1], 
		   aTarget.m_afCent[2], aTarget.m_fDensity);
	}
	m_iNumTgts = m_aTargets.size();
	printf("# %d targets, %d features and %d patch centers\n\n", 
	   m_iNumTgts, iNumFeatures, m_iNumTgts - iNumFeatures);
}

void CPatchTargets::mCalcPatchCenter(int iPatch, float* pfCent)
{
	pfCent[0] = (iPatch % m_aiPatches[0] + 0.5f) * m_afPatSize[0];
	pfCent[1] = (iPatch / m_aiPatches[0] + 0.5f) * m_afPatSize[1];
}

//--------------------------------------------------------------------
// Find the best feature inside the patch. High density and short
// distance to the patch center are preferred.
//--------------------------------------------------------------------
int CPatchTargets::mFindFeature(int iPatch)
{
	float afPatCent[2] = {0.0f};
	mCalcPatchCenter(iPatch, afPatCent);
	int iPatX = iPatch % m_aiPatches[0], iPatY = iPatch / m_aiPatches[0];
	//-----------------
	int iBest = -1;
	float fBest = 0.0f;
	for(int f=0; f<(int)m_aFeatures.size(); f++)
	{	CPatchTarget& aF = m_aFeatures[f];
		if(aF.m_afRaw[0] < 0 || aF.m_afRaw[1] < 0) continue;
		int iX = (int)(aF.m_afRaw[0] / m_afPatSize[0]);
		int iY = (int)(aF.m_afRaw[1] / m_afPatSize[1]);
		if(iX != iPatX || iY != iPatY) continue;
		//----------------
		float fDist = mCalcDist(aF.m_afRaw, afPatCent);
		float fVal = -aF.m_fDensity * expf(-2.0f * fDist * fDist);
		if(fVal <= fBest) continue;
		fBest = fVal;
		iBest = f;
	}
	return iBest;
}

//--------------------------------------------------------------------
// 1. The target is at the patch center in the reference image and in
//    the middle of the sample. x and y are calculated by inverting
//    CFeatGeom::Project.
// 2. The matching follows the sample around the target, and z is
//    fitted afterwards. A feature is hence not required.
//--------------------------------------------------------------------
void CPatchTargets::mUseCenter
(	CPatchTarget* pTarget,
	MAM::CAlignParam* pAlignParam
)
{	int iRefFrm = pAlignParam->GetRefFrame();
	float fTilt = pAlignParam->GetTilt(iRefFrm) * s_fD2R;
	float afUV[2] = {0.0f}, afShift[2] = {0.0f}, afXY[2] = {0.0f};
	pAlignParam->GetShift(iRefFrm, afShift);
	for(int i=0; i<2; i++)
	{	pTarget->m_afRaw[i] = pTarget->m_afPatCent[i];
		afUV[i] = pTarget->m_afRaw[i] - afShift[i] 
		   - m_aiImgSize[i] * 0.5f;
	}
	MAM::CAlignParam::RotShift(afUV, 
	   -pAlignParam->GetTiltAxis(iRefFrm), afXY);
	pTarget->m_afCent[0] = (afXY[0] - m_fSampleZ * sinf(fTilt)) 
	   / cosf(fTilt);
	pTarget->m_afCent[1] = afXY[1];
	pTarget->m_afCent[2] = m_fSampleZ;
}

float CPatchTargets::mCalcDist(float* pfRaw1, float* pfRaw2)
{
	float fX = (pfRaw1[0] - pfRaw2[0]) / m_afPatSize[0];
	float fY = (pfRaw1[1] - pfRaw2[1]) / m_afPatSize[1];
	return sqrtf(fX * fX + fY * fY);
}

void CPatchTargets::Project
(	int iTgt, int iTilt,
	MAM::CAlignParam* pAlignParam,
	float* pfUV
)
{	CPatchTarget& aTarget = m_aTargets[iTgt];
	float afCent[3] = {0.0f};
	memcpy(afCent, aTarget.m_afCent, sizeof(afCent));
	afCent[0] += aTarget.m_fDeltaX;
	afCent[2] += aTarget.m_fDeltaZ;
	FeatAlign::CFeatGeom::Project(afCent, pAlignParam->GetTilt(iTilt),
	   pAlignParam->GetTiltAxis(iTilt), pfUV);
}

//--------------------------------------------------------------------
// The reference image is fixed in the projection matching. The target
// can hence move only along the projection ray of this image:
// dX * cos(refTilt) + dZ * sin(refTilt) = 0.
//--------------------------------------------------------------------
void CPatchTargets::AddDeltaZ
(	int iTgt, float fChange,
	MAM::CAlignParam* pAlignParam
)
{	CPatchTarget& aTarget = m_aTargets[iTgt];
	float fRefTilt = pAlignParam->GetTilt(pAlignParam->GetRefFrame());
	aTarget.m_fDeltaZ += fChange;
	aTarget.m_fDeltaX = -aTarget.m_fDeltaZ * tanf(fRefTilt * s_fD2R);
}

bool CPatchTargets::bInImage
(	int iTgt, int iTilt,
	MAM::CAlignParam* pAlignParam
)
{	float afUV[2] = {0.0f}, afShift[2] = {0.0f};
	this->Project(iTgt, iTilt, pAlignParam, afUV);
	pAlignParam->GetShift(iTilt, afShift);
	for(int i=0; i<2; i++)
	{	float fRaw = afUV[i] + afShift[i] + m_aiImgSize[i] * 0.5f;
		if(fRaw < 0 || fRaw >= m_aiImgSize[i]) return false;
	}
	return true;
}

void CPatchTargets::SaveCsv(void)
{
	CInput* pInput = CInput::GetInstance();
	MD::CTsPackage* pTsPkg = MD::CTsPackage::GetInstance(m_iNthGpu);
	char acFile[512] = {'\0'};
	bool bSave = pInput->GenTmpFile(pTsPkg->m_acMrcMain, 
	   "_Patch3D.csv", acFile);
	if(!bSave) return; // -TmpDir is not given
	FILE* pFile = fopen(acFile, "wt");
	if(pFile == 0L)
	{	printf("Warning: unable to open %s\n\n", acFile);
		return;
	}
	//-----------------
	fprintf(pFile, "# Patches = %d %d\n", m_aiPatches[0], m_aiPatches[1]);
	fprintf(pFile, "# All lengths are in unbinned pixel.\n");
	fprintf(pFile, "# PatX PatY RawX RawY: patch center and target in the "
	   "raw reference image\n");
	fprintf(pFile, "# X Y Z: detected position from rotation center, "
	   "projected as U = X * cos(tilt) + Z * sin(tilt)\n");
	fprintf(pFile, "# DeltaX DeltaZ: fitted correction, not included in X, "
	   "Z, and local shifts.\n");
	fprintf(pFile, "#    X + DeltaX, Y, Z + DeltaZ is the point measured by "
	   "projection matching.\n");
	fprintf(pFile, "# Rms: residual local shifts of good tilts\n");
	fprintf(pFile, "# Feature: 1 for a 3D feature, 0 for the patch center in "
	   "the middle of the sample\n");
	fprintf(pFile, "Patch,PatX,PatY,RawX,RawY,X,Y,Z,Density,Score,"
	   "DeltaX,DeltaZ,Rms,BadTilts,Feature\n");
	for(int i=0; i<m_iNumTgts; i++)
	{	CPatchTarget& aT = m_aTargets[i];
		fprintf(pFile, "%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,"
		   "%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d\n", aT.m_iPatch + 1,
		   aT.m_afPatCent[0], aT.m_afPatCent[1], 
		   aT.m_afRaw[0], aT.m_afRaw[1], aT.m_afCent[0], 
		   aT.m_afCent[1], aT.m_afCent[2], aT.m_fDensity, 
		   aT.m_fScore, aT.m_fDeltaX, aT.m_fDeltaZ, aT.m_fRms, aT.m_iNumBads,
		   aT.m_bFeature ? 1 : 0);
	}
	fclose(pFile);
	printf("GPU %d: patch targets saved: %s\n\n", m_iNthGpu, acFile);
}

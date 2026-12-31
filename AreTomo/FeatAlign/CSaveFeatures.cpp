#include "CFeatAlignInc.h"
#include <Mrcfile/CMrcFileInc.h>
#include <string.h>
#include <stdio.h>

using namespace McAreTomo::AreTomo::FeatAlign;

CSaveFeatures::CSaveFeatures(void)
{
	m_pGeom = 0L;
	m_pSelect = 0L;
	m_iNthGpu = 0;
}

CSaveFeatures::~CSaveFeatures(void)
{
}

void CSaveFeatures::DoIt
(	int iNthGpu, 
	CFeatGeom* pGeom,
	std::vector<CFeature3D>& aFeatures,
	CSelectTargets* pSelect,
	float** ppfVol, 
	float** ppfScores
)
{	m_iNthGpu = iNthGpu;
	m_pGeom = pGeom;
	m_pSelect = pSelect;
	//-----------------------------------------------
	// Nothing is saved if -TmpDir is not given.
	// File names do not end with _Vol.mrc to avoid
	// being taken as final tomograms.
	//-----------------------------------------------
	mSaveVol("_Feat3D.mrc", ppfVol);
	mSaveVol("_Feat3D_Score.mrc", ppfScores);
	mSaveCsv(aFeatures);
	mSavePoints(aFeatures);
}

bool CSaveFeatures::mGenFileName(const char* pcSuffix, char* pcFile)
{
	CInput* pInput = CInput::GetInstance();
	MD::CTsPackage* pTsPkg = MD::CTsPackage::GetInstance(m_iNthGpu);
	return pInput->GenTmpFile(pTsPkg->m_acMrcMain, pcSuffix, pcFile);
}

void CSaveFeatures::mSaveVol(const char* pcSuffix, float** ppfVol)
{
	char acFile[512] = {'\0'};
	if(!mGenFileName(pcSuffix, acFile)) return;
	//-----------------
	Mrc::CSaveMrc saveMrc;
	if(!saveMrc.OpenFile(acFile))
	{	printf("Warning: unable to open %s\n\n", acFile);
		return;
	}
	int* piSize = m_pGeom->m_aiVolSize;
	saveMrc.SetMode(Mrc::eMrcFloat);
	saveMrc.SetExtHeader(0, 0, 0);
	saveMrc.SetImgSize(piSize, piSize[2], 1, m_pGeom->m_fVolPixSize);
	for(int i=0; i<piSize[2]; i++) saveMrc.DoIt(i, ppfVol[i]);
	saveMrc.CloseFile();
	printf("GPU %d: MRC file saved: %s\n", m_iNthGpu, acFile);
}

void CSaveFeatures::mSaveCsv(std::vector<CFeature3D>& aFeatures)
{
	char acFile[512] = {'\0'};
	if(!mGenFileName("_Feat3D.csv", acFile)) return;
	FILE* pFile = fopen(acFile, "wt");
	if(pFile == 0L)
	{	printf("Warning: unable to open %s\n\n", acFile);
		return;
	}
	//-----------------
	CFeatGeom* pG = m_pGeom;
	fprintf(pFile, "# RawPixelSize(A) = %.4f\n", pG->m_fRawPixSize);
	fprintf(pFile, "# RawImageSize = %d %d\n", 
	   pG->m_aiRawSize[0], pG->m_aiRawSize[1]);
	fprintf(pFile, "# VolSize = %d %d %d\n", pG->m_aiVolSize[0],
	   pG->m_aiVolSize[1], pG->m_aiVolSize[2]);
	fprintf(pFile, "# Binning = %.5f %.5f %.5f\n", pG->m_afBinning[0],
	   pG->m_afBinning[1], pG->m_afBinning[2]);
	fprintf(pFile, "# TiltAxis = %.4f\n", pG->m_fTiltAxis);
	fprintf(pFile, "# RefTilt = %.2f\n", pG->m_fRefTilt);
	fprintf(pFile, "# RefSection = %d (1-based in raw MRC file)\n", 
	   pG->m_iRefSec);
	fprintf(pFile, "# RefShift = %.3f %.3f\n", 
	   pG->m_afRefShift[0], pG->m_afRefShift[1]);
	fprintf(pFile, "# SampleZ = %.1f %.1f (same unit as Z)\n", 
	   pG->m_afSlab[0], pG->m_afSlab[1]);
	fprintf(pFile, "# EdgeMargin = %.2f (fraction of x and y sizes, "
	   "volume and raw image)\n", FeatParam::fEdgeMargin);
	fprintf(pFile, "# BoxSize(A) = %.0f\n", FeatParam::fBoxSize);
	fprintf(pFile, "# Background = %.4f %.4f (mean and std of Sigma with "
	   "random shifts, 0 if not measured)\n", 
	   m_pSelect->m_fMean, m_pSelect->m_fStd);
	fprintf(pFile, "# MinSignif = %.2f (threshold of Signif)\n", 
	   FeatParam::fMinSignif);
	fprintf(pFile, "# VoxX VoxY VoxZ: 0-based index in _Feat3D.mrc\n");
	fprintf(pFile, "# X Y Z: unbinned pixel from rotation center, "
	   "projected as U = X * cos(tilt) + Z * sin(tilt)\n");
	fprintf(pFile, "# RawX RawY: 0-based pixel in raw image RefSection\n");
	fprintf(pFile, "# Score: strength of dark x-y structure in the box, "
	   "1 is typical background\n");
	fprintf(pFile, "# Isotropy: 0 for a straight edge, 1 for the same "
	   "structure in all x-y directions\n");
	fprintf(pFile, "# Density: mean of the band-passed density in the "
	   "box in std, negative if darker than surroundings\n");
	fprintf(pFile, "# Sigma: std of the density in the box "
	   "back-projected from all tilt images\n");
	fprintf(pFile, "# Signif: (Sigma - background mean) / background "
	   "std\n");
	fprintf(pFile, "ID,VoxX,VoxY,VoxZ,X,Y,Z,RawX,RawY,"
	   "Score,Isotropy,Density,Sigma,Signif,Cell,Layer\n");
	//-----------------
	for(size_t i=0; i<aFeatures.size(); i++)
	{	CFeature3D& aF = aFeatures[i];
		fprintf(pFile, "%d,%.2f,%.2f,%.2f,%.1f,%.1f,%.1f,"
		   "%.1f,%.1f,%.2f,%.2f,%.2f,%.4f,%.2f,%d,%d\n", (int)i + 1,
		   aF.m_afVox[0], aF.m_afVox[1], aF.m_afVox[2],
		   aF.m_afCent[0], aF.m_afCent[1], aF.m_afCent[2],
		   aF.m_afRaw[0], aF.m_afRaw[1], aF.m_fScore,
		   aF.m_fIsotropy, aF.m_fDensity,
		   aF.m_fSigma, aF.m_fSignif,
		   aF.m_iCell, aF.m_iLayer);
	}
	fclose(pFile);
	printf("GPU %d: 3D features saved: %s\n\n", m_iNthGpu, acFile);
}

//--------------------------------------------------------------------
// Input of IMOD point2model. In IMOD model coordinates the center
// of pixel 0 is at 0.5 in x and y, but at 0 in z.
//--------------------------------------------------------------------
void CSaveFeatures::mSavePoints(std::vector<CFeature3D>& aFeatures)
{
	char acFile[512] = {'\0'};
	if(!mGenFileName("_Feat3D.txt", acFile)) return;
	FILE* pFile = fopen(acFile, "wt");
	if(pFile == 0L) return;
	for(size_t i=0; i<aFeatures.size(); i++)
	{	float* pfVox = aFeatures[i].m_afVox;
		fprintf(pFile, "%9.2f %9.2f %9.2f\n", pfVox[0] + 0.5f,
		   pfVox[1] + 0.5f, pfVox[2]);
	}
	fclose(pFile);
}

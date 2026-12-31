#pragma once
#include "../CAreTomoInc.h"
#include "../ProjAlign/CProjAlignFwd.h"
#include "../MrcUtil/CMrcUtilFwd.h"
#include <cuda.h>
#include <cufft.h>
#include <pthread.h>
#include <vector>

namespace McAreTomo::AreTomo::FeatAlign
{
	struct CFeature3D;
}

namespace McAreTomo::AreTomo::PatchAlign
{

class GExtractPatch
{
public:
	GExtractPatch(void);
	~GExtractPatch(void);
	void SetSizes
	( int* piInSize, bool bInPadded,
	  int* piOutSize, bool bOutPadded
	);
	void DoIt
	( float* gfInImg, int* piShift,
	  bool bRandomFill, float* gfOutImg
	);
private:
	int m_iInImgX;
	int m_iOutImgX;
	int m_aiOutSize[2];
};

class GCommonArea
{
public:
	GCommonArea(void);
	~GCommonArea(void);
	void DoIt
	( float* gfImg1,
	  float* gfImg2,
	  float* gf2Buf2,
	  int* piImgSize,
	  bool bPadded,
	  float* gfCommArea,
	  cudaStream_t stream = 0
	);
private:
	void mFindCommonArea(void);
	void mCenterCommonArea(float* gfCommArea);
	int m_aiImgSize[2];
	int m_iPadX;
	float* m_gfImg1;
	float* m_gfImg2;
	float* m_gfBuf1;
	float* m_gfBuf2;
	cudaStream_t m_stream;
};

class GGenXcfImage
{
public:
	GGenXcfImage(void);
	~GGenXcfImage(void);
	void Clean(void);
	void Setup(int* piCmpSize);
	void DoIt
	( cufftComplex* gCmp1,
	  cufftComplex* gCmp2,
	  float* gfXcfImg,
	  float fBFactor,
	  cudaStream_t stream = 0
	);
	int m_aiXcfSize[2];
private:
	MU::CCufft2D* m_pInverseFFT2D;
};

class GPartialCopy
{
public:
	GPartialCopy(void);
	~GPartialCopy(void);
	void DoIt
	( float* gfSrc, int iSrcSizeX,
	  float* gfDst, int* piDstSize,
	  int iCpySizeX,
	  cudaStream_t stream = 0
	);
	void DoIt
	( float* gfSrcImg, int* piSrcSize, int* piSrcStart,
	  float* gfPatch, int* piPatSize, bool bPadded,
	  cudaStream_t stream = 0
	);
};

class GNormByStd2D
{
public:
	GNormByStd2D(void);
	~GNormByStd2D(void);
	void DoIt(float* gfImg, int* piImgSize, bool bPadded,
	   int* piWinSize, cudaStream_t stream = 0);
};

class CCalcXcfImage
{
public:
	CCalcXcfImage(void);
	~CCalcXcfImage(void);
	void Clean(void);
	void Setup(int* piPatSize); 
	void DoIt
	( float* gfImg1,
	  float* gfImg2,
	  float* gfBuf,
	  int* piImgSize,
	  int* piStart,
	  float* gfXcfImg,
	  int* piXcfSize,
	  float* gfCommArea, 
	  cudaStream_t stream = 0
	);
private:
	void mExtractPatches
	( float* gfImg1, float* gfImg2, 
	  int* piImgSize, int* piStart
	);
	void mNormalize(float* gfPatImg);
	void mRoundEdge(float* gfPatImg);
	//-------------------------------
	int m_aiPatSize[2];
	int m_aiPatPad[2]; // patch padded size
	GGenXcfImage m_GGenXcfImage;
	MU::CCufft2D m_Gfft2D;
	float* m_gfPatImg1;
	float* m_gfPatImg2;
	float* m_gfBuf;
	cudaStream_t m_stream;
};

//-------------------------------------------------------------------
// 3D target of the patch alignment. Lengths are in unbinned pixel.
//-------------------------------------------------------------------
struct CPatchTarget
{
	int m_iPatch;         // index in the grid of patches
	bool m_bFeature;      // false: patch center, no feature in the patch
	float m_afPatCent[2]; // patch center in the raw reference image
	float m_afRaw[2];     // target in the raw reference image
	float m_afCent[3];    // x, y, z relative to the rotation center
	float m_fDensity;     // negative if dense, 0 if not a feature
	float m_fScore;
	float m_fDeltaX;      // correction of x due to m_fDeltaZ
	float m_fDeltaZ;      // fitted correction of z
	float m_fRms;         // rms of residual shifts of good tilts
	int m_iNumBads;       // number of bad tilts
};

//-------------------------------------------------------------------
// 1. Select one 3D feature in each patch. The features are detected
//    by FeatAlign in the volume of the globally aligned tilt series.
//    The patch center is the target if the patch has no feature.
// 2. All projections of the targets are done here so that the start
//    positions and the residual shifts are based on the same geometry.
//-------------------------------------------------------------------
class CPatchTargets
{
public:
	static void CreateInstances(int iNumGpus);
	static void DeleteInstances(void);
	static CPatchTargets* GetInstance(int iNthGpu);
	~CPatchTargets(void);
	void Clean(void);
	//-----------------------------------------------
	// fSampleZ: z center of the sample in unbinned pixel
	//-----------------------------------------------
	void SetFeatures
	( std::vector<FeatAlign::CFeature3D>& aFeatures, float fSampleZ
	);
	void Select(void);
	CPatchTarget* GetTarget(int iTgt) { return &m_aTargets[iTgt]; }
	//-----------------------------------------------
	// Position relative to the center of the tilt
	// image, including m_fDeltaX and m_fDeltaZ but not
	// the global shift.
	//-----------------------------------------------
	void Project
	( int iTgt, int iTilt, 
	  MAM::CAlignParam* pAlignParam, float* pfUV
	);
	//-----------------------------------------------
	// Add fChange to m_fDeltaZ and update m_fDeltaX to
	// keep the position in the reference image.
	//-----------------------------------------------
	void AddDeltaZ
	( int iTgt, float fChange, MAM::CAlignParam* pAlignParam
	);
	bool bInImage
	( int iTgt, int iTilt, MAM::CAlignParam* pAlignParam
	);
	void SaveCsv(void);
	int m_iNumTgts;
	int m_iNthGpu;
private:
	CPatchTargets(void);
	void mCalcPatchCenter(int iPatch, float* pfCent);
	int mFindFeature(int iPatch); // -1 if the patch has no feature
	void mUseCenter(CPatchTarget* pTarget, MAM::CAlignParam* pAlignParam);
	float mCalcDist(float* pfRaw1, float* pfRaw2);
	//-----------------
	std::vector<CPatchTarget> m_aFeatures; // candidates
	std::vector<CPatchTarget> m_aTargets;
	float m_fSampleZ;
	int m_aiImgSize[2];
	int m_aiPatches[2];
	float m_afPatSize[2];
	static CPatchTargets* m_pInstances;
	static int m_iNumGpus;
};

class CFitPatchShifts
{
public:
	CFitPatchShifts(void);
	~CFitPatchShifts(void);
	void Clean(void);
	void Setup
	( MAM::CAlignParam* pFullParam,
	  CPatchTargets* pPatchTargets
	);
	void DoIt
	( MAM::CPatchShifts* pPatchShifts,
	  MAM::CLocalAlignParam* pLocalAlnParam
	);
	int m_iNumPatches;
	int m_iNumTilts;
private:
	float mCalcZs(void);
	float mCalcPatchZ(int iPatch);
	void mCalcLocalShifts(void);
	void mCalcPatchLocalShifts(int iPatch);
	void mScreenPatchLocalShifts(int iPatch);
	void mScreenTiltLocalShifts(int iTilt);
	void mFindOutsides(void);
	void mSetResults(void);
	//-----------------
	MAM::CPatchShifts* m_pPatchShifts;
	MAM::CAlignParam* m_pFullParam;
	MAM::CLocalAlignParam* m_pLocalParam;
	CPatchTargets* m_pPatchTargets;
	float* m_pfMeasuredUs;
	float* m_pfMeasuredVs;
	bool* m_pbOutsides; // target is outside the tilt image
};

class CLocalAlign
{
public:
	CLocalAlign(void);
	~CLocalAlign(void);
	void Setup(int iNthGpu);
	void DoIt(MAM::CAlignParam* pAlignParam, int iTgt);
private:
	MAJ::CProjAlignMain* m_pProjAlignMain;
	int m_iNthGpu;
};

class CPatchAlignMain
{
public:
	static void CreateInstances(int iNumGpus);
	static void DeleteInstances(void);
	static CPatchAlignMain* GetInstance(int iNthGpu);
	//-----------------
	~CPatchAlignMain(void);
	void DoIt(void);
private:
	CPatchAlignMain(void);
	void mAlignStack(int iPatch);
	//-----------------
	MD::CTiltSeries* m_pTiltSeries;
	MAM::CAlignParam* m_pFullParam;
	//-----------------
	MAM::CPatchShifts* m_pPatchShifts;
	MAM::CLocalAlignParam* m_pLocalParam;
	CLocalAlign* m_pLocalAlign;
	int m_iNthGpu;
	//-----------------
	static CPatchAlignMain* m_pInstances;
	static int m_iNumGpus;
};
}

namespace MAP = McAreTomo::AreTomo::PatchAlign;

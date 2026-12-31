#pragma once
#include "../CAreTomoInc.h"
#include "../MrcUtil/CMrcUtilFwd.h"
#include "../../MaUtil/CMaUtilInc.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

namespace McAreTomo::AreTomo::FeatAlign
{
//-------------------------------------------------------------------
// Parameters used in the 3D feature detection. Lengths are in
// Angstrom so that they do not depend on the pixel size.
//-------------------------------------------------------------------
namespace FeatParam
{
	const float fVolPixSize = 15.0f;   // pixel size of volume
	const float fExtZ = 200.0f;        // extra z height, 100 A per side
	const float fMinRes = 100.0f;  //60.0f;   // band-pass short period
	const float fMaxRes = 1000.0f; //2000.0f; // band-pass long period
	const float fMinScore = 1.5f;      // 1 is typical background
	const float fBoxSize = 500.0f;     // feature box size
	const float fEdgeMargin = 0.1f;    // min distance to x-y edges,
	                                   // fraction of image size
	const float fCentRadius = 80.0f;   // radius for centroid
	const float fMinDist = 320.0f;     // min spacing among features,
	                                   // boxes can overlap
	const float fGoodScore = 3.0f;     // selection starts from here and
	const float fScoreStep = 0.25f;    // is lowered to fMinScore
	const int iNumCellsX = 4;          // cells in selection
	const int iNumCellsY = 4;
	const int iNumLayers = 3;
	const int iMaxFeatures = 1000;     // safety limit
	const float fMinSignif = 3.0f;     // min significance of sigma, see
	                                   // CSelectTargets
	const int iNumBackgrounds = 10;    // sets of random shifts
	const int iMinFeatures = 10;       // fewer triggers a warning
}

//-------------------------------------------------------------------
// Parameters used in the refinement of tilt angles
//-------------------------------------------------------------------
namespace RefineParam
{
	const float fMaxCorr = 3.0f;    // limit of total correction in degree
	const float fAngStep = 0.5f;
	const float fMinGap = 0.1f;     // min degree between adjacent tilts
	const float fMaxShift = 30.0f;  // limit of total shift in A
	const float fBoxStep = 35.0f;   // max spacing of box samples in A
	const int iMaxRounds = 6;
	const float fTolerance = 0.1f;  // degree
	const float fMinGain = 0.005f;  // min relative gain of the score
	const int iMinTargets = 10;
}

//-------------------------------------------------------------------
// 1. CFeatGeom converts coordinates among
//    a) voxel: 0-based index in the binned xyz volume;
//    b) centered: unbinned pixel relative to the rotation center.
//       y axis is the tilt axis;
//    c) raw: 0-based pixel in a raw tilt image.
// 2. A centered point (x, y, z) is projected at tilt angle A to
//    u = x * cos(A) + z * sin(A), v = y. PatchAlign uses the same
//    sign. Note that z here has the opposite sign of z in
//    CAlignParam::CalcZInducedShift.
//-------------------------------------------------------------------
class CFeatGeom
{
public:
	CFeatGeom(void);
	~CFeatGeom(void);
	//-----------------------------------------------
	// Project a centered point onto the image at fTilt.
	// pfUV: unbinned pixel relative to the image center
	// without the global shift. fTilt, fTiltAxis: degree
	//-----------------------------------------------
	static void Project
	( float* pfCent, float fTilt, 
	  float fTiltAxis, float* pfUV
	);
	void VoxToCent(float* pfVox, float* pfCent);
	void CentToRaw(float* pfCent, float* pfRaw); // at reference tilt
	bool bInRaw(float* pfRaw, float fMargin); // fraction of size
	//-----------------
	int m_aiVolSize[3];     // voxel
	float m_afBinning[3];
	float m_fVolPixSize;    // Angstrom, after binning
	float m_fRawPixSize;    // Angstrom
	float m_afSlab[2];      // sample z range, centered coordinate
	//-----------------
	int m_aiRawSize[2];
	int m_iRefFrm;          // index after bad images are removed
	int m_iRefSec;          // 1-based section in the raw MRC file
	float m_fRefTilt;       // degree
	float m_fTiltAxis;      // degree
	float m_afRefShift[2];  // global shift at the reference tilt
};

struct CFeature3D
{
	int m_aiPeak[3];   // voxel of the highest score
	float m_afVox[3];
	float m_afCent[3];
	float m_afRaw[2];
	float m_fScore;
	float m_fDensity;  // mean in the box, negative if dark
	float m_fIsotropy; // 0: straight edge, 1: same in all directions
	float m_fSigma;    // std of density in the box, all tilts added
	float m_fSignif;   // (m_fSigma - background) / std of background
	int m_iCell;   // cell index in x-y grid
	int m_iLayer;  // z layer index
};

//-------------------------------------------------------------------
// Separable convolution along one axis. The kernel is truncated and
// renormalized at volume boundaries.
//-------------------------------------------------------------------
class GConvolve3D
{
public:
	GConvolve3D(void);
	~GConvolve3D(void);
	void Clean(void);
	void SetSize(int* piVolSize);
	void SetGaussian(float fSigma);
	void DoIt
	( float* gfIn, float* gfOut, 
	  int iAxis    // 0, 1, 2 for x, y, z
	);
private:
	void mSetWeights(float* pfWeights, int iRadius);
	int m_aiVolSize[3];
	int m_iRadius;
	float* m_gfWeights;
};

//-------------------------------------------------------------------
// Difference of Gaussians. gfVol and gfBuf are overwritten.
//-------------------------------------------------------------------
class GBandPass3D
{
public:
	GBandPass3D(void);
	~GBandPass3D(void);
	void DoIt
	( float* gfVol, float* gfBuf, 
	  int* piVolSize,
	  float fMinPeriod, float fMaxPeriod, // in voxel
	  float* gfOut
	);
};

//-------------------------------------------------------------------
// Set positive values of the band-passed volume to zero. The dense
// features are dark, i.e. negative.
//-------------------------------------------------------------------
class GKeepDark3D
{
public:
	GKeepDark3D(void);
	~GKeepDark3D(void);
	void DoIt(float* gfVol, int* piVolSize);
};

//-------------------------------------------------------------------
// 1. Measure how well the structure around each voxel defines its
//    position in the x-y plane. Gxx, Gyy, and Gxy are the Gaussian
//    weighted averages of the products of the x and y slopes. The
//    eigenvalues of [[Gxx, Gxy], [Gxy, Gyy]] are the mean squared
//    slopes along the directions of most and least change.
// 2. The smaller one is large only if the density changes in all
//    directions. It is small in the background and on straight edges
//    of any orientation.
// 3. On return gfVol has the smaller eigenvalue, gfBuf the ratio of
//    the smaller to the larger one. ppfProds: 3 volume buffers.
//-------------------------------------------------------------------
class GStructScore3D
{
public:
	GStructScore3D(void);
	~GStructScore3D(void);
	void DoIt
	( float* gfVol, float* gfBuf, 
	  float** ppfProds,
	  int* piVolSize, 
	  float* pfSigmas // in voxel, x, y, z
	);
};

class GFindPeaks3D
{
public:
	GFindPeaks3D(void);
	~GFindPeaks3D(void);
	// return number of peaks saved in piPeaks (voxel index)
	int DoIt
	( float* gfVol, int* piVolSize, 
	  float fMinVal,
	  int* piPeaks, int iMaxPeaks
	);
};

//-------------------------------------------------------------------
// Generate a binned SART volume from the globally aligned tilt
// series. The volume is in xyz view.
//-------------------------------------------------------------------
class CGenVolume
{
public:
	CGenVolume(void);
	~CGenVolume(void);
	void Clean(void);
	// Caller frees the returned volume.
	MD::CTiltSeries* DoIt(int iNthGpu, CFeatGeom* pGeom);
	// Aligned and binned tilt series, do not free.
	MD::CTiltSeries* GetAlnSeries(void) { return m_pAlnSeries; }
private:
	void mCheckPositivity(MD::CTiltSeries* pVol);
	MD::CTiltSeries* m_pAlnSeries;
};

class CDetectFeatures3D
{
public:
	CDetectFeatures3D(void);
	~CDetectFeatures3D(void);
	void Clean(void);
	//-----------------------------------------------
	// 1. ppfVol: z sections of volume.
	// 2. return false if GPU memory is insufficient.
	//-----------------------------------------------
	bool DoIt(float** ppfVol, CFeatGeom* pGeom);
	std::vector<CFeature3D> m_aFeatures;
	float** GetScoreVol(void) { return m_ppfScores; } // do not free
private:
	bool mCalcScores(float** ppfVol);
	void mCalcDensity(float* gfVol, float* gfBuf1, float* gfBuf2);
	void mGetSampleVals(float* pfVol, std::vector<float>& aVals);
	float mCalcBackground(void);
	void mFindCandidates(float* gfVol, float fMinVal);
	void mRemoveNeighbors(void);
	void mSelect(void);
	void mSelect(std::vector<CFeature3D>& aFeatures);
	bool mGenFeature(int iPeak, CFeature3D* pFeature);
	void mCalcCentroid(int* piPeak, float* pfVox);
	float mGetScore(int x, int y, int z);
	bool mBoxInRaw(float* pfVox);
	float mCalcMargin(int iAxis); // in voxel, x or y
	//-----------------
	CFeatGeom* m_pGeom;
	float* m_pfScores;
	float* m_pfIsotropy;
	float* m_pfDensity;
	float** m_ppfScores;
};

class CSelectTargets;

class CSaveFeatures
{
public:
	CSaveFeatures(void);
	~CSaveFeatures(void);
	void DoIt
	( int iNthGpu, CFeatGeom* pGeom,
	  std::vector<CFeature3D>& aFeatures,
	  CSelectTargets* pSelect,
	  float** ppfVol, float** ppfScores
	);
private:
	bool mGenFileName(const char* pcSuffix, char* pcFile);
	void mSaveVol(const char* pcSuffix, float** ppfVol);
	void mSaveCsv(std::vector<CFeature3D>& aFeatures);
	void mSavePoints(std::vector<CFeature3D>& aFeatures);
	CFeatGeom* m_pGeom;
	CSelectTargets* m_pSelect;
	int m_iNthGpu;
};

//-------------------------------------------------------------------
// 1. Back-project tilt images into the boxes centered at the targets
//    and calculate the standard deviation (sigma) in each box.
// 2. Target coordinates, shifts, and box sizes are in voxel. Targets
//    are relative to the rotation center.
//-------------------------------------------------------------------
class GTargetSigma
{
public:
	GTargetSigma(void);
	~GTargetSigma(void);
	void Clean(void);
	// return false if GPU memory is insufficient
	bool Setup
	( int* piStkSize, float* pfTargets, int iNumTargets,
	  int iHalf,    // box has 2 * iHalf + 1 samples in x, y, z
	  int iStep,    // voxels between two samples
	  int iMaxCands // max number of candidates in Scan
	);
	void SetImage
	( int iTilt, float* pfImg, 
	  float fMinPeriod, float fMaxPeriod // band-pass, in pixel
	);
	void ClearBoxes(void);
	void AddProj
	( int iTilt, float fTilt, float* pfShift, float fWeight
	);
	//-----------------------------------------------
	// pfCands: tilt angle, x and y shift of each
	// candidate. pfSigmas: iNumCands x iNumTargets,
	// sigma of box * fBoxWeight + image * fImgWeight.
	// The boxes are not changed.
	//-----------------------------------------------
	void Scan
	( int iTilt, float* pfCands, int iNumCands,
	  float fBoxWeight, float fImgWeight, float* pfSigmas
	);
private:
	int m_aiStkSize[3];
	int m_iNumTargets;
	int m_iHalf;
	int m_iStep;
	int m_iVoxels;
	int m_iMaxCands;
	float* m_gfImgs;
	float* m_gfTargets;
	float* m_gfBoxes;
	float4* m_gCands;
	float* m_gfSigmas;
	MU::CCufft2D m_aForwardFFT;
	MU::CCufft2D m_aInverseFFT;
};

//-------------------------------------------------------------------
// Select the features whose sigma is significantly higher than the
// background measured with randomly shifted tilt images.
//-------------------------------------------------------------------
class CSelectTargets
{
public:
	CSelectTargets(void);
	~CSelectTargets(void);
	// On return aFeatures has the selected ones only, in descending
	// order of significance.
	void DoIt
	( int iNthGpu, CFeatGeom* pGeom,
	  std::vector<CFeature3D>& aFeatures,
	  MD::CTiltSeries* pAlnSeries
	);
	// return false if GPU memory is insufficient
	static bool SetupBoxes
	( GTargetSigma* pGSigma, CFeatGeom* pGeom,
	  std::vector<CFeature3D>& aFeatures,
	  MD::CTiltSeries* pAlnSeries,
	  int iMaxCands // see GTargetSigma::Setup
	);
	float m_fMean;  // background, 0 if not measured
	float m_fStd;
private:
	void mCalcSigmas
	( std::vector<float>& aShifts, std::vector<float>& aSigmas
	);
	void mCalcBackground(int iNumCands);
	CFeatGeom* m_pGeom;
	GTargetSigma m_aGSigma;
	int m_iNthGpu;
	int m_iNumTilts;
};

//-------------------------------------------------------------------
// Combine the measured angle corrections of all tilts using the
// squared-exponential covariance between tilts.
//-------------------------------------------------------------------
class CTiltPrior
{
public:
	CTiltPrior(void);
	~CTiltPrior(void);
	void DoIt
	( std::vector<float>& aTilts, std::vector<float>& aMeasured,
	  std::vector<float>& aVars, int iRefTilt,
	  std::vector<float>& aResults
	);
	float m_fSmooth; // degree, size of the smooth part
	float m_fRange;  // degree, range of the smooth part
	float m_fIndep;  // degree, size of the independent part
	static int Limit
	( std::vector<float>& aTilts, std::vector<float>& aVars,
	  int iRefTilt, std::vector<float>& aCorrs
	);
private:
	double mCalcCov(int i, int j, double dS, double dL, double dR);
	double mCalcLikelihood
	( double dS, double dL, double dR, std::vector<double>& aWeights
	);
	std::vector<double> m_aTilts; // without the reference
	std::vector<double> m_aMeas;
	std::vector<double> m_aVars;
	double m_dRefTilt;
};

class CRefineTilts
{
public:
	CRefineTilts(void);
	~CRefineTilts(void);
	bool DoIt
	( int iNthGpu, CFeatGeom* pGeom,
	  std::vector<CFeature3D>& aFeatures, 
	  MD::CTiltSeries* pAlnSeries
	);
	void Apply(void); // update CAlignParam
private:
	bool mSetup
	( std::vector<CFeature3D>& aFeatures, MD::CTiltSeries* pAlnSeries
	);
	void mBuildBoxes(void);
	float mCalcScore(void);
	void mAssignHalves(void);
	void mCalcSelfPart(void);
	float mDoRound(void);
	void mScanTilt
	( int iTilt, bool bScanAngle, float* pfCorr, 
	  float* pfVar, float* pfHalfErr, float* pfShifts
	);
	int mFindPeak(std::vector<double>& aScores, float* pfFrac);
	void mRemoveTrend(void);
	void mRefineShifts(void);
	bool mCheckResults(void);
	void mSaveCsv(void);
	//-----------------
	CFeatGeom* m_pGeom;
	GTargetSigma m_aGSigma;
	CTiltPrior m_aPrior;
	int m_iNthGpu;
	int m_iNumTilts;
	int m_iNumTargets;
	int m_iRefTilt;
	int m_iAngs;
	int m_iShifts;
	int m_iMaxShift; // voxel
	int m_iRounds;
	int m_iAtLimit;  // tilts measured at the limit of correction
	int m_iReordered; // tilts moved to keep the order
	bool m_bGood;
	std::vector<float> m_aTilts;    // before refinement
	std::vector<float> m_aCorrs;
	std::vector<float> m_aMeas;
	std::vector<float> m_aVars;
	std::vector<float> m_aHalfErrs;
	std::vector<float> m_aShifts;   // x, y in voxel
	std::vector<float> m_aSigmas;
	std::vector<int> m_aHalves;
	float m_afScores[2];
	float m_fGain;   // relative gain of the score
	float m_fTrend;
	float m_fSelfPart;
	char m_acResult[128];
};

class CFeatAlignMain
{
public:
	CFeatAlignMain(void);
	~CFeatAlignMain(void);
	bool DoIt(int iNthGpu); // true if tilt angles are changed
	std::vector<CFeature3D> m_aFeatures; // all, for patch alignment
	std::vector<CFeature3D> m_aTargets;  // for refinement of tilt angles
	float m_fSampleZ; // z center of sample, unbinned pixel, see CFeatGeom
};
}

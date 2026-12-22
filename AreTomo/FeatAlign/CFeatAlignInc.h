#pragma once
#include "../CAreTomoInc.h"
#include "../MrcUtil/CMrcUtilFwd.h"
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
	const float fVolPixSize = 10.0f;   // pixel size of volume
	const float fExtZ = 200.0f;        // extra z height, 100 A per side
	const float fMinRes = 100.0f;  //60.0f;   // band-pass short period
	const float fMaxRes = 1000.0f; //2000.0f; // band-pass long period
	const float fMinScore = 1.5f;      // 1 is typical background
	const float fBoxSize = 320.0f;     // feature box size
	const float fEdgeMargin = 0.1f;    // min distance to x-y edges,
	                                   // fraction of image size
	const float fCentRadius = 80.0f;   // radius for centroid
	const float fMinDist = 480.0f;     // min spacing among features
	const float fGoodScore = 3.0f;     // selection starts from here and
	const float fScoreStep = 0.25f;    // is lowered to fMinScore
	const int iNumCellsX = 4;          // cells in selection
	const int iNumCellsY = 4;
	const int iNumLayers = 3;
	const int iMaxFeatures = 100;
	const int iMinFeatures = 10;       // fewer triggers a warning
}

//-------------------------------------------------------------------
// 1. CFeatGeom converts coordinates among
//    a) voxel: 0-based index in the binned xyz volume;
//    b) centered: unbinned pixel relative to the rotation center.
//       y axis is the tilt axis;
//    c) raw: 0-based pixel in a raw tilt image.
// 2. A centered point (x, y, z) is projected at tilt angle A to
//    u = x * cos(A) + z * sin(A), v = y. Note that z here has the
//    opposite sign of z in CFitPatchShifts and
//    CAlignParam::CalcZInducedShift.
//-------------------------------------------------------------------
class CFeatGeom
{
public:
	CFeatGeom(void);
	~CFeatGeom(void);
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
	float m_fIsotropy; // 0: straight edge, 1: same in all directions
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
// 1. Measure how well the structure around each voxel defines its
//    position in the x-y plane. Gxx, Gyy, and Gxy are the Gaussian
//    weighted averages of the products of the x and y slopes. The
//    eigenvalues of [[Gxx, Gxy], [Gxy, Gyy]] are the mean squared
//    slopes along the directions of most and least change.
// 2. The smaller one is large only if the density changes in all
//    directions. It is small in the background and on straight edges
//    of any orientation. Dark and bright features count equally.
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
// Generate a binned WBP volume from the globally aligned tilt
// series. The volume is in xyz view.
//-------------------------------------------------------------------
class CGenVolume
{
public:
	CGenVolume(void);
	~CGenVolume(void);
	// Caller frees the returned volume.
	MD::CTiltSeries* DoIt(int iNthGpu, CFeatGeom* pGeom);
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
	float** m_ppfScores;
};

class CSaveFeatures
{
public:
	CSaveFeatures(void);
	~CSaveFeatures(void);
	void DoIt
	( int iNthGpu, CFeatGeom* pGeom,
	  std::vector<CFeature3D>& aFeatures,
	  float** ppfVol, float** ppfScores
	);
private:
	void mGenFileName(const char* pcSuffix, char* pcFile);
	void mSaveVol(const char* pcSuffix, float** ppfVol);
	void mSaveCsv(std::vector<CFeature3D>& aFeatures);
	void mSavePoints(std::vector<CFeature3D>& aFeatures);
	CFeatGeom* m_pGeom;
	int m_iNthGpu;
};

class CFeatAlignMain
{
public:
	CFeatAlignMain(void);
	~CFeatAlignMain(void);
	void DoIt(int iNthGpu);
};
}

#include "CFeatAlignInc.h"
#include "../MrcUtil/CMrcUtilInc.h"
#include <memory.h>
#include <math.h>

using namespace McAreTomo::AreTomo::FeatAlign;

static float s_fD2R = 0.01745329f;

CFeatGeom::CFeatGeom(void)
{
	memset(m_aiVolSize, 0, sizeof(m_aiVolSize));
	memset(m_aiRawSize, 0, sizeof(m_aiRawSize));
	memset(m_afSlab, 0, sizeof(m_afSlab));
	memset(m_afRefShift, 0, sizeof(m_afRefShift));
	for(int i=0; i<3; i++) m_afBinning[i] = 1.0f;
	m_fVolPixSize = 1.0f;
	m_fRawPixSize = 1.0f;
	m_iRefFrm = 0;
	m_iRefSec = 1;
	m_fRefTilt = 0.0f;
	m_fTiltAxis = 0.0f;
}

CFeatGeom::~CFeatGeom(void)
{
}

//--------------------------------------------------------------------
// The volume is reconstructed by SART. GBackProj interpolates voxel x
// at x in the projection of 0 degree. This differs from GBackProjWbp
// that does it at x + 0.5.
//--------------------------------------------------------------------
void CFeatGeom::VoxToCent(float* pfVox, float* pfCent)
{
	for(int i=0; i<3; i++)
	{	pfCent[i] = (pfVox[i] - m_aiVolSize[i] / 2) * m_afBinning[i];
	}
}

void CFeatGeom::Project
(	float* pfCent, 
	float fTilt, 
	float fTiltAxis, 
	float* pfUV
)
{	float fRad = fTilt * s_fD2R;
	float afXY[2] = {0.0f};
	afXY[0] = pfCent[0] * (float)cos(fRad) + pfCent[2] * (float)sin(fRad);
	afXY[1] = pfCent[1];
	MAM::CAlignParam::RotShift(afXY, fTiltAxis, pfUV);
}

void CFeatGeom::CentToRaw(float* pfCent, float* pfRaw)
{
	CFeatGeom::Project(pfCent, m_fRefTilt, m_fTiltAxis, pfRaw);
	pfRaw[0] += (m_afRefShift[0] + m_aiRawSize[0] * 0.5f);
	pfRaw[1] += (m_afRefShift[1] + m_aiRawSize[1] * 0.5f);
}

//--------------------------------------------------------------------
// Return false if the pixel is closer to the image edges than fMargin
// times the image size.
//--------------------------------------------------------------------
bool CFeatGeom::bInRaw(float* pfRaw, float fMargin)
{
	for(int i=0; i<2; i++)
	{	float fEdge = fMargin * m_aiRawSize[i];
		if(pfRaw[i] < fEdge) return false;
		if(pfRaw[i] > m_aiRawSize[i] - 1 - fEdge) return false;
	}
	return true;
}

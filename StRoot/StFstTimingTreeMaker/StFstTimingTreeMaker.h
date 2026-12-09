#ifndef StFstTimingTreeMaker_h
#define StFstTimingTreeMaker_h

/**
 * StFstTimingTreeMaker
 *
 * Writes a flat ROOT tree with FST raw hits (charge in every time bin) and
 * FST hits (clusters) from StEvent, for FST timing studies.
 *
 * Requirements in the chain:
 *  - StFstRawHitMaker with chain option "fstEvtRawHit" so that raw hits are
 *    copied into StEvent (StFstEvtCollection).
 *  - StFstClusterMaker / StFstHitMaker for StFstHitCollection (optional).
 * Place this maker after those makers (e.g. just before StPicoDstMaker).
 */

#include "StMaker.h"
#include <string>

class TFile;
class TTree;

class StFstTimingTreeMaker : public StMaker
{
public:
   StFstTimingTreeMaker(const char *name = "fstTimingTree");
   virtual ~StFstTimingTreeMaker() {}

   virtual Int_t Init();
   virtual Int_t Make();
   virtual Int_t Finish();

   void setOutputFile(const char *fn) { mOutName = fn; }
   /// Only keep raw hits with seed flag == 1 (default: keep all raw hits)
   void setSeedOnly(bool b = true)     { mSeedOnly = b; }

   static const int kMaxRaw = 20000;
   static const int kMaxHit = 5000;
   static const int kNTb    = 9;

private:
   std::string mOutName;
   bool        mSeedOnly;
   TFile      *mFile;
   TTree      *mTree;

   // event
   Int_t   mRunId, mEventId;
   Float_t mVz;
   // raw hits (one entry per strip)
   Int_t   nRaw;
   Short_t rDisk[kMaxRaw], rWedge[kMaxRaw], rRStrip[kMaxRaw], rPhiStrip[kMaxRaw];
   Short_t rRdo[kMaxRaw], rArm[kMaxRaw], rApv[kMaxRaw], rChan[kMaxRaw];
   Int_t   rGeoId[kMaxRaw], rChannelId[kMaxRaw];
   Short_t rNTb[kMaxRaw], rMaxTb[kMaxRaw], rSeed[kMaxRaw], rIdTruth[kMaxRaw];
   Float_t rQ[kMaxRaw][kNTb], rQErr[kMaxRaw][kNTb];
   // hits (clusters)
   Int_t   nHit;
   Short_t hDisk[kMaxHit], hWedge[kMaxHit], hSensor[kMaxHit], hApv[kMaxHit];
   Short_t hMaxTb[kMaxHit], hNRaw[kMaxHit], hNRawR[kMaxHit], hNRawPhi[kMaxHit], hIdTruth[kMaxHit];
   Float_t hQ[kMaxHit], hQErr[kMaxHit], hMeanR[kMaxHit], hMeanPhi[kMaxHit];
   Float_t hX[kMaxHit], hY[kMaxHit], hZ[kMaxHit];

   ClassDef(StFstTimingTreeMaker, 0)
};

#endif

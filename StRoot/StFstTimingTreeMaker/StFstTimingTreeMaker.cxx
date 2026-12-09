#include "StFstTimingTreeMaker.h"

#include "TFile.h"
#include "TTree.h"

#include "StEvent/StEvent.h"
#include "StEvent/StPrimaryVertex.h"
#include "StEvent/StFstEvtCollection.h"
#include "StEvent/StFstRawHit.h"
#include "StEvent/StFstHitCollection.h"
#include "StEvent/StFstWedgeHitCollection.h"
#include "StEvent/StFstSensorHitCollection.h"
#include "StEvent/StFstHit.h"
#include "StEvent/StFstConsts.h"
#include "StMessMgr.h"

ClassImp(StFstTimingTreeMaker)

StFstTimingTreeMaker::StFstTimingTreeMaker(const char *name)
   : StMaker(name), mOutName("fstTiming.root"), mSeedOnly(false), mFile(0), mTree(0) {}

Int_t StFstTimingTreeMaker::Init()
{
   mFile = new TFile(mOutName.c_str(), "RECREATE");
   mTree = new TTree("fstTiming", "FST raw hits (all time bins) and hits");

   mTree->Branch("runId",   &mRunId,   "runId/I");
   mTree->Branch("eventId", &mEventId, "eventId/I");
   mTree->Branch("vz",      &mVz,      "vz/F");

   mTree->Branch("nRaw",       &nRaw,      "nRaw/I");
   mTree->Branch("rDisk",      rDisk,      "rDisk[nRaw]/S");
   mTree->Branch("rWedge",     rWedge,     "rWedge[nRaw]/S");
   mTree->Branch("rRStrip",    rRStrip,    "rRStrip[nRaw]/S");
   mTree->Branch("rPhiStrip",  rPhiStrip,  "rPhiStrip[nRaw]/S");
   mTree->Branch("rRdo",       rRdo,       "rRdo[nRaw]/S");
   mTree->Branch("rArm",       rArm,       "rArm[nRaw]/S");
   mTree->Branch("rApv",       rApv,       "rApv[nRaw]/S");
   mTree->Branch("rChan",      rChan,      "rChan[nRaw]/S");
   mTree->Branch("rGeoId",     rGeoId,     "rGeoId[nRaw]/I");
   mTree->Branch("rChannelId", rChannelId, "rChannelId[nRaw]/I");
   mTree->Branch("rNTb",       rNTb,       "rNTb[nRaw]/S");
   mTree->Branch("rMaxTb",     rMaxTb,     "rMaxTb[nRaw]/S");
   mTree->Branch("rSeed",      rSeed,      "rSeed[nRaw]/S");
   mTree->Branch("rIdTruth",   rIdTruth,   "rIdTruth[nRaw]/S");
   mTree->Branch("rQ",         rQ,         "rQ[nRaw][9]/F");
   mTree->Branch("rQErr",      rQErr,      "rQErr[nRaw][9]/F");

   mTree->Branch("nHit",     &nHit,    "nHit/I");
   mTree->Branch("hDisk",    hDisk,    "hDisk[nHit]/S");
   mTree->Branch("hWedge",   hWedge,   "hWedge[nHit]/S");
   mTree->Branch("hSensor",  hSensor,  "hSensor[nHit]/S");
   mTree->Branch("hApv",     hApv,     "hApv[nHit]/S");
   mTree->Branch("hMaxTb",   hMaxTb,   "hMaxTb[nHit]/S");
   mTree->Branch("hNRaw",    hNRaw,    "hNRaw[nHit]/S");
   mTree->Branch("hNRawR",   hNRawR,   "hNRawR[nHit]/S");
   mTree->Branch("hNRawPhi", hNRawPhi, "hNRawPhi[nHit]/S");
   mTree->Branch("hIdTruth", hIdTruth, "hIdTruth[nHit]/S");
   mTree->Branch("hQ",       hQ,       "hQ[nHit]/F");
   mTree->Branch("hQErr",    hQErr,    "hQErr[nHit]/F");
   mTree->Branch("hMeanR",   hMeanR,   "hMeanR[nHit]/F");
   mTree->Branch("hMeanPhi", hMeanPhi, "hMeanPhi[nHit]/F");
   mTree->Branch("hX",       hX,       "hX[nHit]/F");
   mTree->Branch("hY",       hY,       "hY[nHit]/F");
   mTree->Branch("hZ",       hZ,       "hZ[nHit]/F");
   return kStOK;
}

Int_t StFstTimingTreeMaker::Make()
{
   StEvent *ev = (StEvent *) GetInputDS("StEvent");
   if (!ev) { LOG_WARN << "StFstTimingTreeMaker: no StEvent" << endm; return kStWarn; }

   mRunId   = ev->runId();
   mEventId = ev->id();
   mVz      = ev->primaryVertex() ? ev->primaryVertex()->position().z() : -999.;
   nRaw = 0; nHit = 0;

   // ---- raw hits: needs chain option fstEvtRawHit
   const StFstEvtCollection *evtColl = ev->fstEvtCollection();
   if (!evtColl) {
      LOG_WARN << "StFstTimingTreeMaker: no StFstEvtCollection (add chain option fstEvtRawHit)" << endm;
   } else {
      const StSPtrVecFstRawHit &raws = evtColl->rawHits();
      for (unsigned int i = 0; i < raws.size() && nRaw < kMaxRaw; ++i) {
         const StFstRawHit *r = raws[i];
         if (!r) continue;
         if (mSeedOnly && r->getSeedhitflag() != 1) continue;
         rDisk[nRaw] = r->getDisk();    rWedge[nRaw] = r->getWedge();
         rRStrip[nRaw] = r->getRStrip(); rPhiStrip[nRaw] = r->getPhiStrip();
         rRdo[nRaw] = r->getRdo();  rArm[nRaw] = r->getArm();
         rApv[nRaw] = r->getApv();  rChan[nRaw] = r->getChannel();
         rGeoId[nRaw] = r->getGeoId(); rChannelId[nRaw] = r->getChannelId();
         rMaxTb[nRaw] = r->getMaxTimeBin();
         rSeed[nRaw] = r->getSeedhitflag();
         rIdTruth[nRaw] = r->getIdTruth();
         // Number of filled time bins: unfilled bins keep the constructor value -999.
         // Loop explicitly: getCharge(tb) for tb out of range silently returns the default bin.
         int ntb = 0;
         for (int tb = 0; tb < kNTb && tb < kFstNumTimeBins; ++tb) {
            rQ[nRaw][tb]    = r->getCharge(tb);
            rQErr[nRaw][tb] = r->getChargeErr(tb);
            if (rQ[nRaw][tb] > -998.) ntb = tb + 1;
         }
         rNTb[nRaw] = ntb;
         ++nRaw;
      }
   }

   // ---- hits (clusters)
   const StFstHitCollection *hitColl = ev->fstHitCollection();
   if (hitColl) {
      for (unsigned int w = 0; w < (unsigned int) kFstNumWedges; ++w) {
         const StFstWedgeHitCollection *wc = hitColl->wedge(w);
         if (!wc) continue;
         for (unsigned int s = 0; s < (unsigned int) kFstNumSensorsPerWedge; ++s) {
            const StFstSensorHitCollection *sc = wc->sensor(s);
            if (!sc) continue;
            const StSPtrVecFstHit &hits = sc->hits();
            for (unsigned int i = 0; i < hits.size() && nHit < kMaxHit; ++i) {
               const StFstHit *h = hits[i];
               if (!h) continue;
               hDisk[nHit] = h->getDisk();   hWedge[nHit] = h->getWedge();
               hSensor[nHit] = h->getSensor(); hApv[nHit] = h->getApv();
               hMaxTb[nHit] = h->getMaxTimeBin();
               hNRaw[nHit] = h->getNRawHits(); hNRawR[nHit] = h->getNRawHitsR();
               hNRawPhi[nHit] = h->getNRawHitsPhi();
               hIdTruth[nHit] = h->idTruth();
               hQ[nHit] = h->charge();  hQErr[nHit] = h->getChargeErr();
               hMeanR[nHit] = h->getMeanRStrip(); hMeanPhi[nHit] = h->getMeanPhiStrip();
               hX[nHit] = h->position().x(); hY[nHit] = h->position().y(); hZ[nHit] = h->position().z();
               ++nHit;
            }
         }
      }
   }

   mTree->Fill();
   return kStOK;
}

Int_t StFstTimingTreeMaker::Finish()
{
   if (mFile) { mFile->cd(); mTree->Write(); mFile->Close(); }
   return kStOK;
}

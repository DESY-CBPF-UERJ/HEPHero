#include "HEPHero.h"
#include "lester_mt2_bisect.h"

//---------------------------------------------------------------------------------------------
// Regions
//---------------------------------------------------------------------------------------------
/*
void HEPHero::Regions(){
    RegionID = -1;

    if( (RecoLepID > 100)
      ){                                        // [DF-SR]
        RegionID = 0;
    }
    else if( (RecoLepID < 100) && 
        (LepLep_deltaM > LEPLEP_DM_CUT)
      ){                                        // [SF-SR]
        RegionID = 1;
    }
    else if( (RecoLepID < 100) &&
        (LepLep_deltaM <= LEPLEP_DM_CUT)
      ){                                        // [DY-CR]
        RegionID = 2;
    }
}
*/

//-------------------------------------------------------------------------------------------------
// Calculate ttbar variables
//-------------------------------------------------------------------------------------------------



//-------------------------------------------------------------------------------------------------
// Jet lep overlap
//-------------------------------------------------------------------------------------------------
void HEPHero::Jet_lep_overlap( float deltaR_cut ){

    Jet_LepOverlap.clear();
    for( unsigned int ijet = 0; ijet < nJet; ++ijet ) {
        Jet_LepOverlap.push_back(false);
    }

    //for( unsigned int iele = 0; iele < nElectron; ++iele ) {
    for( unsigned int iselEle = 0; iselEle < selectedEle.size(); ++iselEle ) {
        int iele = selectedEle.at(iselEle);
        float drMin = 99999.;
        int JetID = -1;
        for( unsigned int ijet = 0; ijet < nJet; ++ijet ) {
            double deta = fabs(Electron_eta[iele] - Jet_eta[ijet]);
            double dphi = fabs(Electron_phi[iele] - Jet_phi[ijet]);
            if( dphi > M_PI ) dphi = 2*M_PI - dphi;
            double dr = sqrt( deta*deta + dphi*dphi );
            if( dr < drMin ){
                drMin = dr;
                JetID = ijet;
            }
        }
        if( (drMin < deltaR_cut) && (JetID >= 0) ){
            //cout << "deltaR " << drMin << " " << endl;
            //cout << "JetID " << JetID << " " << endl;
            Jet_LepOverlap[JetID] = true;
        }
    }

    //for( unsigned int imu = 0; imu < nMuon; ++imu ) {
    for( unsigned int iselMu = 0; iselMu < selectedMu.size(); ++iselMu ) {
        int imu = selectedMu.at(iselMu);
        float drMin = 99999.;
        int JetID = -1;
        for( unsigned int ijet = 0; ijet < nJet; ++ijet ) {
            double deta = fabs(Muon_eta[imu] - Jet_eta[ijet]);
            double dphi = fabs(Muon_phi[imu] - Jet_phi[ijet]);
            if( dphi > M_PI ) dphi = 2*M_PI - dphi;
            double dr = sqrt( deta*deta + dphi*dphi );
            if( dr < drMin ){
                drMin = dr;
                JetID = ijet;
            }
        }
        if( (drMin < deltaR_cut) && (JetID >= 0) ){
            //cout << "deltaR " << drMin << " " << endl;
            //cout << "JetID " << JetID << " " << endl;
            Jet_LepOverlap[JetID] = true;
        }
    }

}


//-------------------------------------------------------------------------------------------------
// Jet selection
//-------------------------------------------------------------------------------------------------
void HEPHero::JetSelection(){

    selectedJet.clear();

    //JESvariation();
    JERvariation();

    Jet_lep_overlap( JET_LEP_DR_ISO_CUT );

    Nbjets = 0;
    Nbjets30 = 0;
    Njets = 0;
    Njets30 = 0;
    Njets_below50 = 0;
    Njets_forward = 0;
    Njets_ISR = 0;
    NPUjets = 0;
    Jet_abseta_max = 0;
    HT = 0;
    HT30 = 0;
    float HPx = 0;
    float HPy = 0;
    float HPx30 = 0;
    float HPy30 = 0;
    for( unsigned int ijet = 0; ijet < nJet; ++ijet ) {

        if( Jet_pt[ijet] <= JET_PT_CUT ) continue;
        if( Jet_jetId[ijet] < JET_ID_WP ) continue;

        if( Jet_LepOverlap[ijet] ) continue;
        if( (Jet_pt[ijet] < 50) && (Jet_puId[ijet] < JET_PUID_WP) ) continue;

        if( abs(Jet_eta[ijet]) >= 5.0 ) continue;
        if( abs(Jet_eta[ijet]) > 1.4 ) Njets_forward += 1;
        if( abs(Jet_eta[ijet]) > Jet_abseta_max ) Jet_abseta_max = abs(Jet_eta[ijet]);
        if( abs(Jet_eta[ijet]) >= JET_ETA_CUT ) continue;
        selectedJet.push_back(ijet);
        TLorentzVector Jet;
        Jet.SetPtEtaPhiE(Jet_pt[ijet], Jet_eta[ijet], Jet_phi[ijet], 0);

        Njets += 1;
        if( Jet_pt[ijet] < 50 ) Njets_below50 += 1;
        if( PileupJet( ijet ) ) NPUjets += 1;
        HT += Jet_pt[ijet];
        HPx += Jet.Px();
        HPy += Jet.Py();
        if( Jet_pt[ijet] > 30 ){
            Njets30 += 1;
            HT30 += Jet_pt[ijet];
            HPx30 += Jet.Px();
            HPy30 += Jet.Py();
        }
        if( JetBTAG( ijet, JET_BTAG_WP ) ){
            Nbjets += 1;
            if( Jet_pt[ijet] > 30 ) Nbjets30 += 1;
        }
        if( Jet_pt[ijet] > 26 ) Njets_ISR += 1;
    }
    MHT = sqrt(HPx*HPx + HPy*HPy);
    MHT30 = sqrt(HPx30*HPx30 + HPy30*HPy30);

    MDT = abs(MHT - MET_pt);

    LeadingJet_pt = 0;
    SubLeadingJet_pt = 0;
    ThirdLeadingJet_pt = 0;
    FourthLeadingJet_pt = 0;
    if( Njets >= 1 ) LeadingJet_pt = Jet_pt[selectedJet.at(0)];
    if( Njets >= 2 ) SubLeadingJet_pt = Jet_pt[selectedJet.at(1)];
    if( Njets >= 3 ) ThirdLeadingJet_pt = Jet_pt[selectedJet.at(2)];
    if( Njets >= 4 ) FourthLeadingJet_pt = Jet_pt[selectedJet.at(3)];

}


//-------------------------------------------------------------------------------------------------
// MET Correction
//-------------------------------------------------------------------------------------------------
void HEPHero::METCorrection(){

    string dsName = _datasetName.substr(0,_datasetName.length()-5);
    string dsNameDY = dsName.substr(0,10);
    string dsNameZZ = dsName.substr(0,6);

    MET_RAW_pt = MET_pt;
    MET_RAW_phi = MET_phi;


    //=====MET XY Correction=======================================================================
    if( apply_met_xy_corr ){

        float floatC = 1.;
        float CorrMET_pt = met_xy_pt_corr->evaluate({MET_pt, MET_phi, PV_npvs*floatC, run*floatC});
        float CorrMET_phi = met_xy_phi_corr->evaluate({MET_pt, MET_phi, PV_npvs*floatC, run*floatC});
        MET_pt = CorrMET_pt;
        MET_phi =  CorrMET_phi;

    }

    MET_XY_pt = MET_pt;
    MET_XY_phi = MET_phi;


    //=====Unclust Energy Variation================================================================
    /*
    if( (_sysName_lateral == "UncMET") && (dataset_group != "Data") && !(apply_met_recoil_corr && (dsNameDY == "DYJetsToLL")) ){
    //if( (_sysName_lateral == "UncMET") && (dataset_group != "Data") ){

        double CorrectedMET_x;
        double CorrectedMET_y;
        if( _Universe == 0 ){
            CorrectedMET_x = MET_pt*cos(MET_phi) - MET_MetUnclustEnUpDeltaX;
            CorrectedMET_y = MET_pt*sin(MET_phi) - MET_MetUnclustEnUpDeltaY;
        }else if( _Universe == 1 ){
            CorrectedMET_x = MET_pt*cos(MET_phi) + MET_MetUnclustEnUpDeltaX;
            CorrectedMET_y = MET_pt*sin(MET_phi) + MET_MetUnclustEnUpDeltaY;
        }

        double CorrectedMET = sqrt(CorrectedMET_x*CorrectedMET_x+CorrectedMET_y*CorrectedMET_y);
        double CorrectedMETPhi;
        if(CorrectedMET_x==0 && CorrectedMET_y>0) CorrectedMETPhi = TMath::Pi();
        else if(CorrectedMET_x==0 && CorrectedMET_y<0 ) CorrectedMETPhi = -TMath::Pi();
        else if(CorrectedMET_x >0) CorrectedMETPhi = TMath::ATan(CorrectedMET_y/CorrectedMET_x);
        else if(CorrectedMET_x <0 && CorrectedMET_y>0) CorrectedMETPhi = TMath::ATan(CorrectedMET_y/CorrectedMET_x) + TMath::Pi();
        else if(CorrectedMET_x <0 && CorrectedMET_y<0) CorrectedMETPhi = TMath::ATan(CorrectedMET_y/CorrectedMET_x) - TMath::Pi();
        else CorrectedMETPhi =0;

        MET_pt = CorrectedMET;
        MET_phi = CorrectedMETPhi;
    }
    */

    MET_Unc_pt = MET_pt;
    MET_Unc_phi = MET_phi;


    //=====JER Correction==========================================================================
    //if( apply_jer_corr && (dataset_group != "Data") && !(apply_met_recoil_corr && ((dsNameDY == "DYJetsToLL") || (dsNameZZ == "ZZTo2L") || (dsNameZZ == "ZZTo4L"))) ){
    //if( apply_jer_corr && (dataset_group != "Data") && !(apply_met_recoil_corr && (dsNameDY == "DYJetsToLL")) ){ // use for normal analysis
    if( apply_jer_corr && (dataset_group != "Data") && !(dsNameDY == "DYJetsToLL") ){  //uncomment this line to produce Zrecoil corrections

        TLorentzVector METLV;
        METLV.SetPtEtaPhiM(MET_pt, 0., MET_phi, 0.);
        METLV += METCorrectionFromJER;

        MET_pt = METLV.Pt();
        MET_phi = METLV.Phi();
    }

    MET_JER_pt = MET_pt;
    MET_JER_phi = MET_phi;


    //=====MET Emulation===========================================================================
    // MET Emulation for regions with more than 2 leptons
    bool control = false;
    double METxcorr;
    double METycorr;

    if( Nleptons == 3 ){
        if( RecoLepID == 31199 ){
            int imu = selectedMu.at(0);
            METxcorr = Muon_pt[imu]*cos(Muon_phi[imu]);
            METycorr = Muon_pt[imu]*sin(Muon_phi[imu]);
            control = true;
        }else if( RecoLepID == 31101 ){
            int iele = selectedEle.at(2);
            METxcorr = Electron_pt[iele]*cos(Electron_phi[iele]);
            METycorr = Electron_pt[iele]*sin(Electron_phi[iele]);
            control = true;
        }else if( RecoLepID == 31112 ){
            int iele = selectedEle.at(0);
            METxcorr = Electron_pt[iele]*cos(Electron_phi[iele]);
            METycorr = Electron_pt[iele]*sin(Electron_phi[iele]);
            control = true;
        }else if( RecoLepID == 31120 ){
            int iele = selectedEle.at(1);
            METxcorr = Electron_pt[iele]*cos(Electron_phi[iele]);
            METycorr = Electron_pt[iele]*sin(Electron_phi[iele]);
            control = true;
        }else if( RecoLepID == 31399 ){
            int iele = selectedEle.at(0);
            METxcorr = Electron_pt[iele]*cos(Electron_phi[iele]);
            METycorr = Electron_pt[iele]*sin(Electron_phi[iele]);
            control = true;
        }else if( RecoLepID == 31301 ){
            int imu = selectedMu.at(2);
            METxcorr = Muon_pt[imu]*cos(Muon_phi[imu]);
            METycorr = Muon_pt[imu]*sin(Muon_phi[imu]);
            control = true;
        }else if( RecoLepID == 31312 ){
            int imu = selectedMu.at(0);
            METxcorr = Muon_pt[imu]*cos(Muon_phi[imu]);
            METycorr = Muon_pt[imu]*sin(Muon_phi[imu]);
            control = true;
        }else if( RecoLepID == 31320 ){
            int imu = selectedMu.at(1);
            METxcorr = Muon_pt[imu]*cos(Muon_phi[imu]);
            METycorr = Muon_pt[imu]*sin(Muon_phi[imu]);
            control = true;
        }
    }

    if( Nleptons == 4 ){
        if( RecoLepID == 41199 ){
            int imu1 = selectedMu.at(0);
            int imu2 = selectedMu.at(1);
            METxcorr = Muon_pt[imu1]*cos(Muon_phi[imu1]) + Muon_pt[imu2]*cos(Muon_phi[imu2]);
            METycorr = Muon_pt[imu1]*sin(Muon_phi[imu1]) + Muon_pt[imu2]*sin(Muon_phi[imu2]);
            control = true;
        }else if( RecoLepID == 41101 ){
            int iele1 = selectedEle.at(2);
            int iele2 = selectedEle.at(3);
            METxcorr = Electron_pt[iele1]*cos(Electron_phi[iele1]) + Electron_pt[iele2]*cos(Electron_phi[iele2]);
            METycorr = Electron_pt[iele1]*sin(Electron_phi[iele1]) + Electron_pt[iele2]*sin(Electron_phi[iele2]);
            control = true;
        }else if( RecoLepID == 41102 ){
            int iele1 = selectedEle.at(1);
            int iele2 = selectedEle.at(3);
            METxcorr = Electron_pt[iele1]*cos(Electron_phi[iele1]) + Electron_pt[iele2]*cos(Electron_phi[iele2]);
            METycorr = Electron_pt[iele1]*sin(Electron_phi[iele1]) + Electron_pt[iele2]*sin(Electron_phi[iele2]);
            control = true;
        }else if( RecoLepID == 41103 ){
            int iele1 = selectedEle.at(1);
            int iele2 = selectedEle.at(2);
            METxcorr = Electron_pt[iele1]*cos(Electron_phi[iele1]) + Electron_pt[iele2]*cos(Electron_phi[iele2]);
            METycorr = Electron_pt[iele1]*sin(Electron_phi[iele1]) + Electron_pt[iele2]*sin(Electron_phi[iele2]);
            control = true;
        }else if( RecoLepID == 41112 ){
            int iele1 = selectedEle.at(3);
            int iele2 = selectedEle.at(0);
            METxcorr = Electron_pt[iele1]*cos(Electron_phi[iele1]) + Electron_pt[iele2]*cos(Electron_phi[iele2]);
            METycorr = Electron_pt[iele1]*sin(Electron_phi[iele1]) + Electron_pt[iele2]*sin(Electron_phi[iele2]);
            control = true;
        }else if( RecoLepID == 41113 ){
            int iele1 = selectedEle.at(2);
            int iele2 = selectedEle.at(0);
            METxcorr = Electron_pt[iele1]*cos(Electron_phi[iele1]) + Electron_pt[iele2]*cos(Electron_phi[iele2]);
            METycorr = Electron_pt[iele1]*sin(Electron_phi[iele1]) + Electron_pt[iele2]*sin(Electron_phi[iele2]);
            control = true;
        }else if( RecoLepID == 41123 ){
            int iele1 = selectedEle.at(0);
            int iele2 = selectedEle.at(1);
            METxcorr = Electron_pt[iele1]*cos(Electron_phi[iele1]) + Electron_pt[iele2]*cos(Electron_phi[iele2]);
            METycorr = Electron_pt[iele1]*sin(Electron_phi[iele1]) + Electron_pt[iele2]*sin(Electron_phi[iele2]);
            control = true;
        }else if( RecoLepID == 41399 ){
            int iele1 = selectedEle.at(0);
            int iele2 = selectedEle.at(1);
            METxcorr = Electron_pt[iele1]*cos(Electron_phi[iele1]) + Electron_pt[iele2]*cos(Electron_phi[iele2]);
            METycorr = Electron_pt[iele1]*sin(Electron_phi[iele1]) + Electron_pt[iele2]*sin(Electron_phi[iele2]);
            control = true;
        }else if( RecoLepID == 41301 ){
            int imu1 = selectedMu.at(2);
            int imu2 = selectedMu.at(3);
            METxcorr = Muon_pt[imu1]*cos(Muon_phi[imu1]) + Muon_pt[imu2]*cos(Muon_phi[imu2]);
            METycorr = Muon_pt[imu1]*sin(Muon_phi[imu1]) + Muon_pt[imu2]*sin(Muon_phi[imu2]);
            control = true;
        }else if( RecoLepID == 41302 ){
            int imu1 = selectedMu.at(1);
            int imu2 = selectedMu.at(3);
            METxcorr = Muon_pt[imu1]*cos(Muon_phi[imu1]) + Muon_pt[imu2]*cos(Muon_phi[imu2]);
            METycorr = Muon_pt[imu1]*sin(Muon_phi[imu1]) + Muon_pt[imu2]*sin(Muon_phi[imu2]);
            control = true;
        }else if( RecoLepID == 41303 ){
            int imu1 = selectedMu.at(1);
            int imu2 = selectedMu.at(2);
            METxcorr = Muon_pt[imu1]*cos(Muon_phi[imu1]) + Muon_pt[imu2]*cos(Muon_phi[imu2]);
            METycorr = Muon_pt[imu1]*sin(Muon_phi[imu1]) + Muon_pt[imu2]*sin(Muon_phi[imu2]);
            control = true;
        }else if( RecoLepID == 41312 ){
            int imu1 = selectedMu.at(3);
            int imu2 = selectedMu.at(0);
            METxcorr = Muon_pt[imu1]*cos(Muon_phi[imu1]) + Muon_pt[imu2]*cos(Muon_phi[imu2]);
            METycorr = Muon_pt[imu1]*sin(Muon_phi[imu1]) + Muon_pt[imu2]*sin(Muon_phi[imu2]);
            control = true;
        }else if( RecoLepID == 41313 ){
            int imu1 = selectedMu.at(2);
            int imu2 = selectedMu.at(0);
            METxcorr = Muon_pt[imu1]*cos(Muon_phi[imu1]) + Muon_pt[imu2]*cos(Muon_phi[imu2]);
            METycorr = Muon_pt[imu1]*sin(Muon_phi[imu1]) + Muon_pt[imu2]*sin(Muon_phi[imu2]);
            control = true;
        }else if( RecoLepID == 41323 ){
            int imu1 = selectedMu.at(0);
            int imu2 = selectedMu.at(1);
            METxcorr = Muon_pt[imu1]*cos(Muon_phi[imu1]) + Muon_pt[imu2]*cos(Muon_phi[imu2]);
            METycorr = Muon_pt[imu1]*sin(Muon_phi[imu1]) + Muon_pt[imu2]*sin(Muon_phi[imu2]);
            control = true;
        }
    }

    if( control ){
        double EmulatedMET_x = MET_pt*cos(MET_phi) + METxcorr;
        double EmulatedMET_y = MET_pt*sin(MET_phi) + METycorr;

        double EmulatedMET_pt = sqrt(EmulatedMET_x*EmulatedMET_x+EmulatedMET_y*EmulatedMET_y);

        double EmulatedMET_phi;
        if(EmulatedMET_x==0 && EmulatedMET_y>0) EmulatedMET_phi = TMath::Pi();
        else if(EmulatedMET_x==0 && EmulatedMET_y<0 )EmulatedMET_phi = -TMath::Pi();
        else if(EmulatedMET_x >0) EmulatedMET_phi = TMath::ATan(EmulatedMET_y/EmulatedMET_x);
        else if(EmulatedMET_x <0 && EmulatedMET_y>0) EmulatedMET_phi = TMath::ATan(EmulatedMET_y/EmulatedMET_x) + TMath::Pi();
        else if(EmulatedMET_x <0 && EmulatedMET_y<0) EmulatedMET_phi = TMath::ATan(EmulatedMET_y/EmulatedMET_x) - TMath::Pi();
        else EmulatedMET_phi =0;

        MET_pt = EmulatedMET_pt;
        MET_phi = EmulatedMET_phi;
    }

    MET_Emu_pt = MET_pt;
    MET_Emu_phi = MET_phi;

    //=====NEW MET Significance===========================================================================
    double MET_px = MET_pt*cos(MET_phi);
    double MET_py = MET_pt*sin(MET_phi);

    double det = MET_covXX * MET_covYY - MET_covXY * MET_covXY;

    // invert matrix
    double ncov_xx = MET_covYY / det;
    double ncov_xy = -MET_covXY / det;
    double ncov_yy = MET_covXX / det;

    MET_sig = MET_px * MET_px * ncov_xx + 2 * MET_px * MET_py * ncov_xy + MET_py * MET_py * ncov_yy;

}


//-------------------------------------------------------------------------------------------------
// Lepton selection
//-------------------------------------------------------------------------------------------------
void HEPHero::LeptonSelection(){

    selectedEle.clear();
    selectedMu.clear();
    Min_dilep_deltaR = 999999;

    for( unsigned int iele = 0; iele < nElectron; ++iele ) {
        if( abs(Electron_eta[iele]) >= ELECTRON_ETA_CUT ) continue;
        if( !ElectronID( iele, ELECTRON_ID_WP ) ) continue;
        if( (abs(Electron_eta[iele] + Electron_deltaEtaSC[iele]) > ELECTRON_GAP_LOWER_CUT) &&
            (abs(Electron_eta[iele] + Electron_deltaEtaSC[iele]) < ELECTRON_GAP_UPPER_CUT) ) continue;
        if( Electron_pt[iele] <= ELECTRON_PT_CUT ) continue;

        TLorentzVector Ele_test;
        Ele_test.SetPtEtaPhiM(Electron_pt[iele], Electron_eta[iele], Electron_phi[iele], Electron_pdg_mass);
        for( unsigned int iselele = 0; iselele < selectedEle.size(); ++iselele ) {
            int iele_sel = selectedEle[iselele];
            TLorentzVector Ele_sel;
            Ele_sel.SetPtEtaPhiM(Electron_pt[iele_sel], Electron_eta[iele_sel], Electron_phi[iele_sel], Electron_pdg_mass);
            float dilep_deltaR = Ele_test.DeltaR( Ele_sel );
            if( dilep_deltaR < Min_dilep_deltaR ) Min_dilep_deltaR = dilep_deltaR;
        }

        selectedEle.push_back(iele);
    }

    for( unsigned int imu = 0; imu < nMuon; ++imu ) {
        Muon_raw_pt[imu] = Muon_pt[imu];
        if( abs(Muon_eta[imu]) >= MUON_ETA_CUT ) continue;
        if( !MuonID( imu, MUON_ID_WP ) ) continue;
        if( !MuonISO( imu, MUON_ISO_WP ) ) continue;

        if( apply_muon_roc_corr ) Muon_pt[imu] = Muon_pt[imu]*muon_roc_corr.GetCorrection( Muon_charge[imu], Muon_pt[imu], Muon_eta[imu], Muon_phi[imu], (Muon_genPartIdx[imu]>=0) ? true : false, (Muon_genPartIdx[imu]>=0) ? GenPart_pt[Muon_genPartIdx[imu]] : 0., Muon_nTrackerLayers[imu], (dataset_group=="Data") );

        if( Muon_pt[imu] <= MUON_PT_CUT ) continue;

        TLorentzVector Mu_test;
        Mu_test.SetPtEtaPhiM(Muon_pt[imu], Muon_eta[imu], Muon_phi[imu], Muon_pdg_mass);
        for( unsigned int iselmu = 0; iselmu < selectedMu.size(); ++iselmu ) {
            int imu_sel = selectedMu[iselmu];
            TLorentzVector Mu_sel;
            Mu_sel.SetPtEtaPhiM(Muon_pt[imu_sel], Muon_eta[imu_sel], Muon_phi[imu_sel], Muon_pdg_mass);
            float dilep_deltaR = Mu_test.DeltaR( Mu_sel );
            if( dilep_deltaR < Min_dilep_deltaR ) Min_dilep_deltaR = dilep_deltaR;
        }
        for( unsigned int iselele = 0; iselele < selectedEle.size(); ++iselele ) {
            int iele_sel = selectedEle[iselele];
            TLorentzVector Ele_sel;
            Ele_sel.SetPtEtaPhiM(Electron_pt[iele_sel], Electron_eta[iele_sel], Electron_phi[iele_sel], Electron_pdg_mass);
            float dilep_deltaR = Mu_test.DeltaR( Ele_sel );
            if( dilep_deltaR < Min_dilep_deltaR ) Min_dilep_deltaR = dilep_deltaR;
        }

        selectedMu.push_back(imu);
    }

    Nelectrons = selectedEle.size();
    Nmuons = selectedMu.size();
    Nleptons = Nelectrons + Nmuons;

    /*
    RecoLepID = 0;
    if( (Nelectrons == 2) && (Nmuons == 0) ){
        int iele_1 = selectedEle.at(0);
        int iele_2 = selectedEle.at(1);
        if( Electron_charge[iele_1]*Electron_charge[iele_2] < 0 ) RecoLepID = 11;   // 2 Electrons OS
    }else if( (Nelectrons == 0) && (Nmuons == 2) ){
        int imu_1 = selectedMu.at(0);
        int imu_2 = selectedMu.at(1);
        if( Muon_charge[imu_1]*Muon_charge[imu_2] < 0 ) RecoLepID = 13;             // 2 Muons OS
    }else if( (Nelectrons == 1) && (Nmuons == 1) ){
        int iele = selectedEle.at(0);
        int imu = selectedMu.at(0);
        if( Electron_charge[iele]*Muon_charge[imu] < 0 ){
            if( Electron_pt[iele] > Muon_pt[imu] ){
                RecoLepID = 1113;                                                   // 1 Electron and 1 Muon OS
            }else{
                RecoLepID = 1311;                                                   // 1 Muon and 1 Electron OS
            }
        }
    //-----------------------------------------------------------------------------------------------
    }else if( (Nelectrons == 2) && (Nmuons == 1) ){
        int iele_0 = selectedEle.at(0);
        int iele_1 = selectedEle.at(1);
        if( Electron_charge[iele_0]*Electron_charge[iele_1] < 0 ) RecoLepID = 31199;  // 2 Electrons OS & 1 Muon
    }else if( (Nelectrons == 1) && (Nmuons == 2) ){
        int imu_0 = selectedMu.at(0);
        int imu_1 = selectedMu.at(1);
        if( Muon_charge[imu_0]*Muon_charge[imu_1] < 0 ) RecoLepID = 31399;            // 2 Muons OS & 1 Electron
    }else if( (Nelectrons == 3) && (Nmuons == 0) ){
        int iele_0 = selectedEle.at(0);
        int iele_1 = selectedEle.at(1);
        int iele_2 = selectedEle.at(2);
        int ele_charge_prod_01 = Electron_charge[iele_0]*Electron_charge[iele_1];
        int ele_charge_prod_12 = Electron_charge[iele_1]*Electron_charge[iele_2];
        int ele_charge_prod_20 = Electron_charge[iele_2]*Electron_charge[iele_0];
        TLorentzVector ele_0;
        TLorentzVector ele_1;
        TLorentzVector ele_2;
        ele_0.SetPtEtaPhiM(Electron_pt[iele_0], Electron_eta[iele_0], Electron_phi[iele_0], Electron_pdg_mass);
        ele_1.SetPtEtaPhiM(Electron_pt[iele_1], Electron_eta[iele_1], Electron_phi[iele_1], Electron_pdg_mass);
        ele_2.SetPtEtaPhiM(Electron_pt[iele_2], Electron_eta[iele_2], Electron_phi[iele_2], Electron_pdg_mass);
        if( (ele_charge_prod_01 < 0) && (ele_charge_prod_12 < 0) ){
            float DeltaM_01 = abs( (ele_0 + ele_1).M() - Z_pdg_mass );
            float DeltaM_12 = abs( (ele_1 + ele_2).M() - Z_pdg_mass );
            if( DeltaM_01 < DeltaM_12 ){
                RecoLepID = 31101;                                                    // 2 Electrons OS & 1 Electron
            }else{
                RecoLepID = 31112;                                                    // 2 Electrons OS & 1 Electron
            }
        }else if( (ele_charge_prod_01 < 0) && (ele_charge_prod_20 < 0) ){
            float DeltaM_01 = abs( (ele_0 + ele_1).M() - Z_pdg_mass );
            float DeltaM_20 = abs( (ele_2 + ele_0).M() - Z_pdg_mass );
            if( DeltaM_01 < DeltaM_20 ){
                RecoLepID = 31101;                                                    // 2 Electrons OS & 1 Electron
            }else{
                RecoLepID = 31120;                                                    // 2 Electrons OS & 1 Electron
            }
        }else if( (ele_charge_prod_20 < 0) && (ele_charge_prod_12 < 0) ){
            float DeltaM_20 = abs( (ele_2 + ele_0).M() - Z_pdg_mass );
            float DeltaM_12 = abs( (ele_1 + ele_2).M() - Z_pdg_mass );
            if( DeltaM_20 < DeltaM_12 ){
                RecoLepID = 31120;                                                    // 2 Electrons OS & 1 Electron
            }else{
                RecoLepID = 31112;                                                    // 2 Electrons OS & 1 Electron
            }
        }
    }else if( (Nelectrons == 0) && (Nmuons == 3) ){
        int imu_0 = selectedMu.at(0);
        int imu_1 = selectedMu.at(1);
        int imu_2 = selectedMu.at(2);
        int mu_charge_prod_01 = Muon_charge[imu_0]*Muon_charge[imu_1];
        int mu_charge_prod_12 = Muon_charge[imu_1]*Muon_charge[imu_2];
        int mu_charge_prod_20 = Muon_charge[imu_2]*Muon_charge[imu_0];
        TLorentzVector mu_0;
        TLorentzVector mu_1;
        TLorentzVector mu_2;
        mu_0.SetPtEtaPhiM(Muon_pt[imu_0], Muon_eta[imu_0], Muon_phi[imu_0], Muon_pdg_mass);
        mu_1.SetPtEtaPhiM(Muon_pt[imu_1], Muon_eta[imu_1], Muon_phi[imu_1], Muon_pdg_mass);
        mu_2.SetPtEtaPhiM(Muon_pt[imu_2], Muon_eta[imu_2], Muon_phi[imu_2], Muon_pdg_mass);
        if( (mu_charge_prod_01 < 0) && (mu_charge_prod_12 < 0) ){
            float DeltaM_01 = abs( (mu_0 + mu_1).M() - Z_pdg_mass );
            float DeltaM_12 = abs( (mu_1 + mu_2).M() - Z_pdg_mass );
            if( DeltaM_01 < DeltaM_12 ){
                RecoLepID = 31301;                                                    // 2 Muons OS & 1 Muon
            }else{
                RecoLepID = 31312;                                                    // 2 Muons OS & 1 Muon
            }
        }else if( (mu_charge_prod_01 < 0) && (mu_charge_prod_20 < 0) ){
            float DeltaM_01 = abs( (mu_0 + mu_1).M() - Z_pdg_mass );
            float DeltaM_20 = abs( (mu_2 + mu_0).M() - Z_pdg_mass );
            if( DeltaM_01 < DeltaM_20 ){
                RecoLepID = 31301;                                                    // 2 Muons OS & 1 Muon
            }else{
                RecoLepID = 31320;                                                    // 2 Muons OS & 1 Muon
            }
        }else if( (mu_charge_prod_20 < 0) && (mu_charge_prod_12 < 0) ){
            float DeltaM_20 = abs( (mu_2 + mu_0).M() - Z_pdg_mass );
            float DeltaM_12 = abs( (mu_1 + mu_2).M() - Z_pdg_mass );
            if( DeltaM_20 < DeltaM_12 ){
                RecoLepID = 31320;                                                    // 2 Muons OS & 1 Muon
            }else{
                RecoLepID = 31312;                                                    // 2 Muons OS & 1 Muon
            }
        }
    //-----------------------------------------------------------------------------------------------
    }else if( (Nelectrons == 2) && (Nmuons == 2) ){
        int iele_0 = selectedEle.at(0);
        int iele_1 = selectedEle.at(1);
        int imu_0 = selectedMu.at(0);
        int imu_1 = selectedMu.at(1);
        int ele_charge_prod = Electron_charge[iele_0]*Electron_charge[iele_1];
        int mu_charge_prod = Muon_charge[imu_0]*Muon_charge[imu_1];
        //if( (ele_charge_prod < 0) && (mu_charge_prod > 0) ){
        //    RecoLepID = 411;                                                        // 2 Electrons OS & 2 Muons
        //}else if( (ele_charge_prod > 0) && (mu_charge_prod < 0) ){
        //    RecoLepID = 413;                                                        // 2 Muons OS & 2 Electrons
        if( (ele_charge_prod < 0) && (mu_charge_prod < 0) ){
            TLorentzVector ele_0;
            TLorentzVector ele_1;
            TLorentzVector mu_0;
            TLorentzVector mu_1;
            ele_0.SetPtEtaPhiM(Electron_pt[iele_0], Electron_eta[iele_0], Electron_phi[iele_0], Electron_pdg_mass);
            ele_1.SetPtEtaPhiM(Electron_pt[iele_1], Electron_eta[iele_1], Electron_phi[iele_1], Electron_pdg_mass);
            mu_0.SetPtEtaPhiM(Muon_pt[imu_0], Muon_eta[imu_0], Muon_phi[imu_0], Muon_pdg_mass);
            mu_1.SetPtEtaPhiM(Muon_pt[imu_1], Muon_eta[imu_1], Muon_phi[imu_1], Muon_pdg_mass);
            float DeltaM_2ele = abs( (ele_0 + ele_1).M() - Z_pdg_mass );
            float DeltaM_2mu = abs( (mu_0 + mu_1).M() - Z_pdg_mass );
            if( DeltaM_2ele < DeltaM_2mu ){
                RecoLepID = 41199;                                                    // 2 Electrons OS & 2 Muons OS
            }else{
                RecoLepID = 41399;                                                    // 2 Muons OS & 2 Electrons OS
            }
        }
    }else if( (Nelectrons == 4) && (Nmuons == 0) ){
        int iele_0 = selectedEle.at(0);
        int iele_1 = selectedEle.at(1);
        int iele_2 = selectedEle.at(2);
        int iele_3 = selectedEle.at(3);
        int ele_charge_prod_01 = Electron_charge[iele_0]*Electron_charge[iele_1];
        int ele_charge_prod_02 = Electron_charge[iele_0]*Electron_charge[iele_2];
        int ele_charge_prod_03 = Electron_charge[iele_0]*Electron_charge[iele_3];
        int ele_charge_prod_12 = Electron_charge[iele_1]*Electron_charge[iele_2];
        int ele_charge_prod_13 = Electron_charge[iele_1]*Electron_charge[iele_3];
        int ele_charge_prod_23 = Electron_charge[iele_2]*Electron_charge[iele_3];
        TLorentzVector ele_0;
        TLorentzVector ele_1;
        TLorentzVector ele_2;
        TLorentzVector ele_3;
        ele_0.SetPtEtaPhiM(Electron_pt[iele_0], Electron_eta[iele_0], Electron_phi[iele_0], Electron_pdg_mass);
        ele_1.SetPtEtaPhiM(Electron_pt[iele_1], Electron_eta[iele_1], Electron_phi[iele_1], Electron_pdg_mass);
        ele_2.SetPtEtaPhiM(Electron_pt[iele_2], Electron_eta[iele_2], Electron_phi[iele_2], Electron_pdg_mass);
        ele_3.SetPtEtaPhiM(Electron_pt[iele_3], Electron_eta[iele_3], Electron_phi[iele_3], Electron_pdg_mass);
        float DeltaM_A = 9999999999.;
        float DeltaM_B = 9999999999.;
        float DeltaM_C = 9999999999.;
        int position_A;
        int position_B;
        int position_C;
        if( (ele_charge_prod_01 < 0) && (ele_charge_prod_23 < 0) ){
            float DeltaM_01 = abs( (ele_0 + ele_1).M() - Z_pdg_mass );
            float DeltaM_23 = abs( (ele_2 + ele_3).M() - Z_pdg_mass );
            if( DeltaM_01 < DeltaM_23 ){
                DeltaM_A = DeltaM_01;
                position_A = 1;
            }else{
                DeltaM_A = DeltaM_23;
                position_A = 2;
            }
        }else if( (ele_charge_prod_02 < 0) && (ele_charge_prod_13 < 0) ){
            float DeltaM_02 = abs( (ele_0 + ele_2).M() - Z_pdg_mass );
            float DeltaM_13 = abs( (ele_1 + ele_3).M() - Z_pdg_mass );
            if( DeltaM_02 < DeltaM_13 ){
                DeltaM_B = DeltaM_02;
                position_B = 1;
            }else{
                DeltaM_B = DeltaM_13;
                position_B = 2;
            }
        }else if( (ele_charge_prod_03 < 0) && (ele_charge_prod_12 < 0) ){
            float DeltaM_03 = abs( (ele_0 + ele_3).M() - Z_pdg_mass );
            float DeltaM_12 = abs( (ele_1 + ele_2).M() - Z_pdg_mass );
            if( DeltaM_03 < DeltaM_12 ){
                DeltaM_C = DeltaM_03;
                position_C = 1;
            }else{
                DeltaM_C = DeltaM_12;
                position_C = 2;
            }
        }

        if( (DeltaM_A < DeltaM_B) && (DeltaM_A < DeltaM_C) ){
            if( position_A == 1 ){
                RecoLepID = 41101;                                                  // 2 Electrons OS & 2 Electrons OS
            }else if( position_A == 2 ){
                RecoLepID = 41123;                                                  // 2 Electrons OS & 2 Electrons OS
            }
        }else if( (DeltaM_B < DeltaM_A) && (DeltaM_B < DeltaM_C) ){
            if( position_B == 1 ){
                RecoLepID = 41102;                                                  // 2 Electrons OS & 2 Electrons OS
            }else if( position_B == 2 ){
                RecoLepID = 41113;                                                  // 2 Electrons OS & 2 Electrons OS
            }
        }else if( (DeltaM_C < DeltaM_A) && (DeltaM_C < DeltaM_B) ){
            if( position_C == 1 ){
                RecoLepID = 41103;                                                  // 2 Electrons OS & 2 Electrons OS
            }else if( position_C == 2 ){
                RecoLepID = 41112;                                                  // 2 Electrons OS & 2 Electrons OS
            }
        }
    }else if( (Nelectrons == 0) && (Nmuons == 4) ){
        int imu_0 = selectedMu.at(0);
        int imu_1 = selectedMu.at(1);
        int imu_2 = selectedMu.at(2);
        int imu_3 = selectedMu.at(3);
        int mu_charge_prod_01 = Muon_charge[imu_0]*Muon_charge[imu_1];
        int mu_charge_prod_02 = Muon_charge[imu_0]*Muon_charge[imu_2];
        int mu_charge_prod_03 = Muon_charge[imu_0]*Muon_charge[imu_3];
        int mu_charge_prod_12 = Muon_charge[imu_1]*Muon_charge[imu_2];
        int mu_charge_prod_13 = Muon_charge[imu_1]*Muon_charge[imu_3];
        int mu_charge_prod_23 = Muon_charge[imu_2]*Muon_charge[imu_3];
        TLorentzVector mu_0;
        TLorentzVector mu_1;
        TLorentzVector mu_2;
        TLorentzVector mu_3;
        mu_0.SetPtEtaPhiM(Muon_pt[imu_0], Muon_eta[imu_0], Muon_phi[imu_0], Muon_pdg_mass);
        mu_1.SetPtEtaPhiM(Muon_pt[imu_1], Muon_eta[imu_1], Muon_phi[imu_1], Muon_pdg_mass);
        mu_2.SetPtEtaPhiM(Muon_pt[imu_2], Muon_eta[imu_2], Muon_phi[imu_2], Muon_pdg_mass);
        mu_3.SetPtEtaPhiM(Muon_pt[imu_3], Muon_eta[imu_3], Muon_phi[imu_3], Muon_pdg_mass);
        float DeltaM_A = 9999999999.;
        float DeltaM_B = 9999999999.;
        float DeltaM_C = 9999999999.;
        int position_A;
        int position_B;
        int position_C;
        if( (mu_charge_prod_01 < 0) && (mu_charge_prod_23 < 0) ){
            float DeltaM_01 = abs( (mu_0 + mu_1).M() - Z_pdg_mass );
            float DeltaM_23 = abs( (mu_2 + mu_3).M() - Z_pdg_mass );
            if( DeltaM_01 < DeltaM_23 ){
                DeltaM_A = DeltaM_01;
                position_A = 1;
            }else{
                DeltaM_A = DeltaM_23;
                position_A = 2;
            }
        }else if( (mu_charge_prod_02 < 0) && (mu_charge_prod_13 < 0) ){
            float DeltaM_02 = abs( (mu_0 + mu_2).M() - Z_pdg_mass );
            float DeltaM_13 = abs( (mu_1 + mu_3).M() - Z_pdg_mass );
            if( DeltaM_02 < DeltaM_13 ){
                DeltaM_B = DeltaM_02;
                position_B = 1;
            }else{
                DeltaM_B = DeltaM_13;
                position_B = 2;
            }
        }else if( (mu_charge_prod_03 < 0) && (mu_charge_prod_12 < 0) ){
            float DeltaM_03 = abs( (mu_0 + mu_3).M() - Z_pdg_mass );
            float DeltaM_12 = abs( (mu_1 + mu_2).M() - Z_pdg_mass );
            if( DeltaM_03 < DeltaM_12 ){
                DeltaM_C = DeltaM_03;
                position_C = 1;
            }else{
                DeltaM_C = DeltaM_12;
                position_C = 2;
            }
        }

        if( (DeltaM_A < DeltaM_B) && (DeltaM_A < DeltaM_C) ){
            if( position_A == 1 ){
                RecoLepID = 41301;                                                  // 2 Muons OS & 2 Muons OS
            }else if( position_A == 2 ){
                RecoLepID = 41323;                                                  // 2 Muons OS & 2 Muons OS
            }
        }else if( (DeltaM_B < DeltaM_A) && (DeltaM_B < DeltaM_C) ){
            if( position_B == 1 ){
                RecoLepID = 41302;                                                  // 2 Muons OS & 2 Muons OS
            }else if( position_B == 2 ){
                RecoLepID = 41313;                                                  // 2 Muons OS & 2 Muons OS
            }
        }else if( (DeltaM_C < DeltaM_A) && (DeltaM_C < DeltaM_B) ){
            if( position_C == 1 ){
                RecoLepID = 41303;                                                  // 2 Muons OS & 2 Muons OS
            }else if( position_C == 2 ){
                RecoLepID = 41312;                                                  // 2 Muons OS & 2 Muons OS
            }
        }
    }

    */

}


//-------------------------------------------------------------------------------------------------
// Get Leading and Trailing Leptons
//-------------------------------------------------------------------------------------------------
/*
void HEPHero::Get_LeadingAndTrailing_Lepton_Variables(){

    IdxLeadingLep = -1;
    IdxTrailingLep = -1;
    if( RecoLepID == 11 ){
        IdxLeadingLep = selectedEle.at(0);
        IdxTrailingLep = selectedEle.at(1);
        LeadingLep_pt = Electron_pt[IdxLeadingLep];
        LeadingLep_eta = Electron_eta[IdxLeadingLep];
        LeadingLep_charge = Electron_charge[IdxLeadingLep];
        TrailingLep_pt = Electron_pt[IdxTrailingLep];
        TrailingLep_eta = Electron_eta[IdxTrailingLep];
        TrailingLep_charge = Electron_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Electron_pt[IdxLeadingLep], Electron_eta[IdxLeadingLep], Electron_phi[IdxLeadingLep], Electron_pdg_mass);
        lep_2.SetPtEtaPhiM(Electron_pt[IdxTrailingLep], Electron_eta[IdxTrailingLep], Electron_phi[IdxTrailingLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 13 ){
        IdxLeadingLep = selectedMu.at(0);
        IdxTrailingLep = selectedMu.at(1);
        LeadingLep_pt = Muon_pt[IdxLeadingLep];
        LeadingLep_eta = Muon_eta[IdxLeadingLep];
        LeadingLep_charge = Muon_charge[IdxLeadingLep];
        TrailingLep_pt = Muon_pt[IdxTrailingLep];
        TrailingLep_eta = Muon_eta[IdxTrailingLep];
        TrailingLep_charge = Muon_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Muon_pt[IdxLeadingLep], Muon_eta[IdxLeadingLep], Muon_phi[IdxLeadingLep], Muon_pdg_mass);
        lep_2.SetPtEtaPhiM(Muon_pt[IdxTrailingLep], Muon_eta[IdxTrailingLep], Muon_phi[IdxTrailingLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 1113 ){
        IdxLeadingLep = selectedEle.at(0);
        IdxTrailingLep = selectedMu.at(0);
        LeadingLep_pt = Electron_pt[IdxLeadingLep];
        LeadingLep_eta = Electron_eta[IdxLeadingLep];
        LeadingLep_charge = Electron_charge[IdxLeadingLep];
        TrailingLep_pt = Muon_pt[IdxTrailingLep];
        TrailingLep_charge = Muon_charge[IdxTrailingLep];
        TrailingLep_eta = Muon_eta[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Electron_pt[IdxLeadingLep], Electron_eta[IdxLeadingLep], Electron_phi[IdxLeadingLep], Electron_pdg_mass);
        lep_2.SetPtEtaPhiM(Muon_pt[IdxTrailingLep], Muon_eta[IdxTrailingLep], Muon_phi[IdxTrailingLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 1311 ){
        IdxLeadingLep = selectedMu.at(0);
        IdxTrailingLep = selectedEle.at(0);
        LeadingLep_pt = Muon_pt[IdxLeadingLep];
        LeadingLep_eta = Muon_eta[IdxLeadingLep];
        LeadingLep_charge = Muon_charge[IdxLeadingLep];
        TrailingLep_pt = Electron_pt[IdxTrailingLep];
        TrailingLep_eta = Electron_eta[IdxTrailingLep];
        TrailingLep_charge = Electron_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Muon_pt[IdxLeadingLep], Muon_eta[IdxLeadingLep], Muon_phi[IdxLeadingLep], Muon_pdg_mass);
        lep_2.SetPtEtaPhiM(Electron_pt[IdxTrailingLep], Electron_eta[IdxTrailingLep], Electron_phi[IdxTrailingLep], Electron_pdg_mass);
    }
    else if( (RecoLepID == 31199) || (RecoLepID == 41199) || (RecoLepID == 31101) || (RecoLepID == 41101) ){
        IdxLeadingLep = selectedEle.at(0);
        IdxTrailingLep = selectedEle.at(1);
        LeadingLep_pt = Electron_pt[IdxLeadingLep];
        LeadingLep_eta = Electron_eta[IdxLeadingLep];
        LeadingLep_charge = Electron_charge[IdxLeadingLep];
        TrailingLep_pt = Electron_pt[IdxTrailingLep];
        TrailingLep_eta = Electron_eta[IdxTrailingLep];
        TrailingLep_charge = Electron_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Electron_pt[IdxLeadingLep], Electron_eta[IdxLeadingLep], Electron_phi[IdxLeadingLep], Electron_pdg_mass);
        lep_2.SetPtEtaPhiM(Electron_pt[IdxTrailingLep], Electron_eta[IdxTrailingLep], Electron_phi[IdxTrailingLep], Electron_pdg_mass);
    }
    else if( (RecoLepID == 31399) || (RecoLepID == 41399) || (RecoLepID == 31301) || (RecoLepID == 41301) ){
        IdxLeadingLep = selectedMu.at(0);
        IdxTrailingLep = selectedMu.at(1);
        LeadingLep_pt = Muon_pt[IdxLeadingLep];
        LeadingLep_eta = Muon_eta[IdxLeadingLep];
        LeadingLep_charge = Muon_charge[IdxLeadingLep];
        TrailingLep_pt = Muon_pt[IdxTrailingLep];
        TrailingLep_eta = Muon_eta[IdxTrailingLep];
        TrailingLep_charge = Muon_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Muon_pt[IdxLeadingLep], Muon_eta[IdxLeadingLep], Muon_phi[IdxLeadingLep], Muon_pdg_mass);
        lep_2.SetPtEtaPhiM(Muon_pt[IdxTrailingLep], Muon_eta[IdxTrailingLep], Muon_phi[IdxTrailingLep], Muon_pdg_mass);
    }
    else if( (RecoLepID == 31112) || (RecoLepID == 41112) ){
        IdxLeadingLep = selectedEle.at(1);
        IdxTrailingLep = selectedEle.at(2);
        LeadingLep_pt = Electron_pt[IdxLeadingLep];
        LeadingLep_eta = Electron_eta[IdxLeadingLep];
        LeadingLep_charge = Electron_charge[IdxLeadingLep];
        TrailingLep_pt = Electron_pt[IdxTrailingLep];
        TrailingLep_eta = Electron_eta[IdxTrailingLep];
        TrailingLep_charge = Electron_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Electron_pt[IdxLeadingLep], Electron_eta[IdxLeadingLep], Electron_phi[IdxLeadingLep], Electron_pdg_mass);
        lep_2.SetPtEtaPhiM(Electron_pt[IdxTrailingLep], Electron_eta[IdxTrailingLep], Electron_phi[IdxTrailingLep], Electron_pdg_mass);
    }
    else if( (RecoLepID == 31312) || (RecoLepID == 41312) ){
        IdxLeadingLep = selectedMu.at(1);
        IdxTrailingLep = selectedMu.at(2);
        LeadingLep_pt = Muon_pt[IdxLeadingLep];
        LeadingLep_eta = Muon_eta[IdxLeadingLep];
        LeadingLep_charge = Muon_charge[IdxLeadingLep];
        TrailingLep_pt = Muon_pt[IdxTrailingLep];
        TrailingLep_eta = Muon_eta[IdxTrailingLep];
        TrailingLep_charge = Muon_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Muon_pt[IdxLeadingLep], Muon_eta[IdxLeadingLep], Muon_phi[IdxLeadingLep], Muon_pdg_mass);
        lep_2.SetPtEtaPhiM(Muon_pt[IdxTrailingLep], Muon_eta[IdxTrailingLep], Muon_phi[IdxTrailingLep], Muon_pdg_mass);
    }
    else if( (RecoLepID == 31120) || (RecoLepID == 41102) ){
        IdxLeadingLep = selectedEle.at(0);
        IdxTrailingLep = selectedEle.at(2);
        LeadingLep_pt = Electron_pt[IdxLeadingLep];
        LeadingLep_eta = Electron_eta[IdxLeadingLep];
        LeadingLep_charge = Electron_charge[IdxLeadingLep];
        TrailingLep_pt = Electron_pt[IdxTrailingLep];
        TrailingLep_eta = Electron_eta[IdxTrailingLep];
        TrailingLep_charge = Electron_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Electron_pt[IdxLeadingLep], Electron_eta[IdxLeadingLep], Electron_phi[IdxLeadingLep], Electron_pdg_mass);
        lep_2.SetPtEtaPhiM(Electron_pt[IdxTrailingLep], Electron_eta[IdxTrailingLep], Electron_phi[IdxTrailingLep], Electron_pdg_mass);
    }
    else if( (RecoLepID == 31320) || (RecoLepID == 41302) ){
        IdxLeadingLep = selectedMu.at(0);
        IdxTrailingLep = selectedMu.at(2);
        LeadingLep_pt = Muon_pt[IdxLeadingLep];
        LeadingLep_eta = Muon_eta[IdxLeadingLep];
        LeadingLep_charge = Muon_charge[IdxLeadingLep];
        TrailingLep_pt = Muon_pt[IdxTrailingLep];
        TrailingLep_eta = Muon_eta[IdxTrailingLep];
        TrailingLep_charge = Muon_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Muon_pt[IdxLeadingLep], Muon_eta[IdxLeadingLep], Muon_phi[IdxLeadingLep], Muon_pdg_mass);
        lep_2.SetPtEtaPhiM(Muon_pt[IdxTrailingLep], Muon_eta[IdxTrailingLep], Muon_phi[IdxTrailingLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 41103 ){
        IdxLeadingLep = selectedEle.at(0);
        IdxTrailingLep = selectedEle.at(3);
        LeadingLep_pt = Electron_pt[IdxLeadingLep];
        LeadingLep_eta = Electron_eta[IdxLeadingLep];
        LeadingLep_charge = Electron_charge[IdxLeadingLep];
        TrailingLep_pt = Electron_pt[IdxTrailingLep];
        TrailingLep_eta = Electron_eta[IdxTrailingLep];
        TrailingLep_charge = Electron_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Electron_pt[IdxLeadingLep], Electron_eta[IdxLeadingLep], Electron_phi[IdxLeadingLep], Electron_pdg_mass);
        lep_2.SetPtEtaPhiM(Electron_pt[IdxTrailingLep], Electron_eta[IdxTrailingLep], Electron_phi[IdxTrailingLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 41303 ){
        IdxLeadingLep = selectedMu.at(0);
        IdxTrailingLep = selectedMu.at(3);
        LeadingLep_pt = Muon_pt[IdxLeadingLep];
        LeadingLep_eta = Muon_eta[IdxLeadingLep];
        LeadingLep_charge = Muon_charge[IdxLeadingLep];
        TrailingLep_pt = Muon_pt[IdxTrailingLep];
        TrailingLep_eta = Muon_eta[IdxTrailingLep];
        TrailingLep_charge = Muon_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Muon_pt[IdxLeadingLep], Muon_eta[IdxLeadingLep], Muon_phi[IdxLeadingLep], Muon_pdg_mass);
        lep_2.SetPtEtaPhiM(Muon_pt[IdxTrailingLep], Muon_eta[IdxTrailingLep], Muon_phi[IdxTrailingLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 41113 ){
        IdxLeadingLep = selectedEle.at(1);
        IdxTrailingLep = selectedEle.at(3);
        LeadingLep_pt = Electron_pt[IdxLeadingLep];
        LeadingLep_eta = Electron_eta[IdxLeadingLep];
        LeadingLep_charge = Electron_charge[IdxLeadingLep];
        TrailingLep_pt = Electron_pt[IdxTrailingLep];
        TrailingLep_eta = Electron_eta[IdxTrailingLep];
        TrailingLep_charge = Electron_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Electron_pt[IdxLeadingLep], Electron_eta[IdxLeadingLep], Electron_phi[IdxLeadingLep], Electron_pdg_mass);
        lep_2.SetPtEtaPhiM(Electron_pt[IdxTrailingLep], Electron_eta[IdxTrailingLep], Electron_phi[IdxTrailingLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 41313 ){
        IdxLeadingLep = selectedMu.at(1);
        IdxTrailingLep = selectedMu.at(3);
        LeadingLep_pt = Muon_pt[IdxLeadingLep];
        LeadingLep_eta = Muon_eta[IdxLeadingLep];
        LeadingLep_charge = Muon_charge[IdxLeadingLep];
        TrailingLep_pt = Muon_pt[IdxTrailingLep];
        TrailingLep_eta = Muon_eta[IdxTrailingLep];
        TrailingLep_charge = Muon_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Muon_pt[IdxLeadingLep], Muon_eta[IdxLeadingLep], Muon_phi[IdxLeadingLep], Muon_pdg_mass);
        lep_2.SetPtEtaPhiM(Muon_pt[IdxTrailingLep], Muon_eta[IdxTrailingLep], Muon_phi[IdxTrailingLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 41123 ){
        IdxLeadingLep = selectedEle.at(2);
        IdxTrailingLep = selectedEle.at(3);
        LeadingLep_pt = Electron_pt[IdxLeadingLep];
        LeadingLep_eta = Electron_eta[IdxLeadingLep];
        LeadingLep_charge = Electron_charge[IdxLeadingLep];
        TrailingLep_pt = Electron_pt[IdxTrailingLep];
        TrailingLep_eta = Electron_eta[IdxTrailingLep];
        TrailingLep_charge = Electron_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Electron_pt[IdxLeadingLep], Electron_eta[IdxLeadingLep], Electron_phi[IdxLeadingLep], Electron_pdg_mass);
        lep_2.SetPtEtaPhiM(Electron_pt[IdxTrailingLep], Electron_eta[IdxTrailingLep], Electron_phi[IdxTrailingLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 41323 ){
        IdxLeadingLep = selectedMu.at(2);
        IdxTrailingLep = selectedMu.at(3);
        LeadingLep_pt = Muon_pt[IdxLeadingLep];
        LeadingLep_eta = Muon_eta[IdxLeadingLep];
        LeadingLep_charge = Muon_charge[IdxLeadingLep];
        TrailingLep_pt = Muon_pt[IdxTrailingLep];
        TrailingLep_eta = Muon_eta[IdxTrailingLep];
        TrailingLep_charge = Muon_charge[IdxTrailingLep];
        lep_1.SetPtEtaPhiM(Muon_pt[IdxLeadingLep], Muon_eta[IdxLeadingLep], Muon_phi[IdxLeadingLep], Muon_pdg_mass);
        lep_2.SetPtEtaPhiM(Muon_pt[IdxTrailingLep], Muon_eta[IdxTrailingLep], Muon_phi[IdxTrailingLep], Muon_pdg_mass);
    }

}
*/

//-------------------------------------------------------------------------------------------------
// Get Third and Fourth Leptons
//-------------------------------------------------------------------------------------------------
/*
void HEPHero::Get_ThirdAndFourth_Lepton_Variables(){

    IdxThirdLep = -1;
    IdxFourthLep = -1;

    //-----------------------------------------------------------------------------------
    // 3 Leptons
    //-----------------------------------------------------------------------------------
    if( RecoLepID == 31199 ){
        IdxThirdLep = selectedMu.at(0);
        lep_3.SetPtEtaPhiM(Muon_pt[IdxThirdLep], Muon_eta[IdxThirdLep], Muon_phi[IdxThirdLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 31101 ){
        IdxThirdLep = selectedEle.at(2);
        lep_3.SetPtEtaPhiM(Electron_pt[IdxThirdLep], Electron_eta[IdxThirdLep], Electron_phi[IdxThirdLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 31112 ){
        IdxThirdLep = selectedEle.at(0);
        lep_3.SetPtEtaPhiM(Electron_pt[IdxThirdLep], Electron_eta[IdxThirdLep], Electron_phi[IdxThirdLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 31120 ){
        IdxThirdLep = selectedEle.at(1);
        lep_3.SetPtEtaPhiM(Electron_pt[IdxThirdLep], Electron_eta[IdxThirdLep], Electron_phi[IdxThirdLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 31399 ){
        IdxThirdLep = selectedEle.at(0);
        lep_3.SetPtEtaPhiM(Electron_pt[IdxThirdLep], Electron_eta[IdxThirdLep], Electron_phi[IdxThirdLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 31301 ){
        IdxThirdLep = selectedMu.at(2);
        lep_3.SetPtEtaPhiM(Muon_pt[IdxThirdLep], Muon_eta[IdxThirdLep], Muon_phi[IdxThirdLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 31312 ){
        IdxThirdLep = selectedMu.at(0);
        lep_3.SetPtEtaPhiM(Muon_pt[IdxThirdLep], Muon_eta[IdxThirdLep], Muon_phi[IdxThirdLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 31320 ){
        IdxThirdLep = selectedMu.at(1);
        lep_3.SetPtEtaPhiM(Muon_pt[IdxThirdLep], Muon_eta[IdxThirdLep], Muon_phi[IdxThirdLep], Muon_pdg_mass);
    }
    //-----------------------------------------------------------------------------------
    // 4 Leptons
    //-----------------------------------------------------------------------------------
    else if( RecoLepID == 41199 ){
        IdxThirdLep = selectedMu.at(0);
        IdxFourthLep = selectedMu.at(1);
        lep_3.SetPtEtaPhiM(Muon_pt[IdxThirdLep], Muon_eta[IdxThirdLep], Muon_phi[IdxThirdLep], Muon_pdg_mass);
        lep_4.SetPtEtaPhiM(Muon_pt[IdxFourthLep], Muon_eta[IdxFourthLep], Muon_phi[IdxFourthLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 41101 ){
        IdxThirdLep = selectedEle.at(2);
        IdxFourthLep = selectedEle.at(3);
        lep_3.SetPtEtaPhiM(Electron_pt[IdxThirdLep], Electron_eta[IdxThirdLep], Electron_phi[IdxThirdLep], Electron_pdg_mass);
        lep_4.SetPtEtaPhiM(Electron_pt[IdxFourthLep], Electron_eta[IdxFourthLep], Electron_phi[IdxFourthLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 41102 ){
        IdxThirdLep = selectedEle.at(1);
        IdxFourthLep = selectedEle.at(3);
        lep_3.SetPtEtaPhiM(Electron_pt[IdxThirdLep], Electron_eta[IdxThirdLep], Electron_phi[IdxThirdLep], Electron_pdg_mass);
        lep_4.SetPtEtaPhiM(Electron_pt[IdxFourthLep], Electron_eta[IdxFourthLep], Electron_phi[IdxFourthLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 41103 ){
        IdxThirdLep = selectedEle.at(1);
        IdxFourthLep = selectedEle.at(2);
        lep_3.SetPtEtaPhiM(Electron_pt[IdxThirdLep], Electron_eta[IdxThirdLep], Electron_phi[IdxThirdLep], Electron_pdg_mass);
        lep_4.SetPtEtaPhiM(Electron_pt[IdxFourthLep], Electron_eta[IdxFourthLep], Electron_phi[IdxFourthLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 41112 ){
        IdxThirdLep = selectedEle.at(0);
        IdxFourthLep = selectedEle.at(3);
        lep_3.SetPtEtaPhiM(Electron_pt[IdxThirdLep], Electron_eta[IdxThirdLep], Electron_phi[IdxThirdLep], Electron_pdg_mass);
        lep_4.SetPtEtaPhiM(Electron_pt[IdxFourthLep], Electron_eta[IdxFourthLep], Electron_phi[IdxFourthLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 41113 ){
        IdxThirdLep = selectedEle.at(0);
        IdxFourthLep = selectedEle.at(2);
        lep_3.SetPtEtaPhiM(Electron_pt[IdxThirdLep], Electron_eta[IdxThirdLep], Electron_phi[IdxThirdLep], Electron_pdg_mass);
        lep_4.SetPtEtaPhiM(Electron_pt[IdxFourthLep], Electron_eta[IdxFourthLep], Electron_phi[IdxFourthLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 41123 ){
        IdxThirdLep = selectedEle.at(0);
        IdxFourthLep = selectedEle.at(1);
        lep_3.SetPtEtaPhiM(Electron_pt[IdxThirdLep], Electron_eta[IdxThirdLep], Electron_phi[IdxThirdLep], Electron_pdg_mass);
        lep_4.SetPtEtaPhiM(Electron_pt[IdxFourthLep], Electron_eta[IdxFourthLep], Electron_phi[IdxFourthLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 41399 ){
        IdxThirdLep = selectedEle.at(0);
        IdxFourthLep = selectedEle.at(1);
        lep_3.SetPtEtaPhiM(Electron_pt[IdxThirdLep], Electron_eta[IdxThirdLep], Electron_phi[IdxThirdLep], Electron_pdg_mass);
        lep_4.SetPtEtaPhiM(Electron_pt[IdxFourthLep], Electron_eta[IdxFourthLep], Electron_phi[IdxFourthLep], Electron_pdg_mass);
    }
    else if( RecoLepID == 41301 ){
        IdxThirdLep = selectedMu.at(2);
        IdxFourthLep = selectedMu.at(3);
        lep_3.SetPtEtaPhiM(Muon_pt[IdxThirdLep], Muon_eta[IdxThirdLep], Muon_phi[IdxThirdLep], Muon_pdg_mass);
        lep_4.SetPtEtaPhiM(Muon_pt[IdxFourthLep], Muon_eta[IdxFourthLep], Muon_phi[IdxFourthLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 41302 ){
        IdxThirdLep = selectedMu.at(1);
        IdxFourthLep = selectedMu.at(3);
        lep_3.SetPtEtaPhiM(Muon_pt[IdxThirdLep], Muon_eta[IdxThirdLep], Muon_phi[IdxThirdLep], Muon_pdg_mass);
        lep_4.SetPtEtaPhiM(Muon_pt[IdxFourthLep], Muon_eta[IdxFourthLep], Muon_phi[IdxFourthLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 41303 ){
        IdxThirdLep = selectedMu.at(1);
        IdxFourthLep = selectedMu.at(2);
        lep_3.SetPtEtaPhiM(Muon_pt[IdxThirdLep], Muon_eta[IdxThirdLep], Muon_phi[IdxThirdLep], Muon_pdg_mass);
        lep_4.SetPtEtaPhiM(Muon_pt[IdxFourthLep], Muon_eta[IdxFourthLep], Muon_phi[IdxFourthLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 41312 ){
        IdxThirdLep = selectedMu.at(0);
        IdxFourthLep = selectedMu.at(3);
        lep_3.SetPtEtaPhiM(Muon_pt[IdxThirdLep], Muon_eta[IdxThirdLep], Muon_phi[IdxThirdLep], Muon_pdg_mass);
        lep_4.SetPtEtaPhiM(Muon_pt[IdxFourthLep], Muon_eta[IdxFourthLep], Muon_phi[IdxFourthLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 41313 ){
        IdxThirdLep = selectedMu.at(0);
        IdxFourthLep = selectedMu.at(2);
        lep_3.SetPtEtaPhiM(Muon_pt[IdxThirdLep], Muon_eta[IdxThirdLep], Muon_phi[IdxThirdLep], Muon_pdg_mass);
        lep_4.SetPtEtaPhiM(Muon_pt[IdxFourthLep], Muon_eta[IdxFourthLep], Muon_phi[IdxFourthLep], Muon_pdg_mass);
    }
    else if( RecoLepID == 41323 ){
        IdxThirdLep = selectedMu.at(0);
        IdxFourthLep = selectedMu.at(1);
        lep_3.SetPtEtaPhiM(Muon_pt[IdxThirdLep], Muon_eta[IdxThirdLep], Muon_phi[IdxThirdLep], Muon_pdg_mass);
        lep_4.SetPtEtaPhiM(Muon_pt[IdxFourthLep], Muon_eta[IdxFourthLep], Muon_phi[IdxFourthLep], Muon_pdg_mass);
    }

}
*/


//-------------------------------------------------------------------------------------------------
// Get Trailing Lepton, and calculate LepLep variables
//-------------------------------------------------------------------------------------------------
/*
void HEPHero::Get_Leptonic_Info( bool get12, bool get34){

    if( get12 ) Get_LeadingAndTrailing_Lepton_Variables();

    if( get34 ) Get_ThirdAndFourth_Lepton_Variables();

}
*/


//-------------------------------------------------------------------------------------------------
// Get Trailing Lepton, and calculate LepLep variables
//-------------------------------------------------------------------------------------------------
/*
void HEPHero::Get_LepLep_Variables( bool get12, bool get34){

    if( get12 ){
        Get_LeadingAndTrailing_Lepton_Variables();

        //float Delta_eta = abs( lep_1.Eta() - lep_2.Eta() );
        //float Delta_phi = abs( lep_1.Phi() - lep_2.Phi() );
        //if( Delta_phi > M_PI ) Delta_phi = 2*M_PI - Delta_phi;
        //LepLep_deltaR = sqrt( pow(Delta_phi,2) + pow(Delta_eta,2) );
        LepLep_deltaR = lep_1.DeltaR( lep_2 );

        LepLep = lep_1 + lep_2;
        LepLep_mass = LepLep.M();
        LepLep_deltaM = abs( LepLep_mass - Z_pdg_mass );
        LepLep_pt = LepLep.Pt();
        LepLep_phi = LepLep.Phi();
        LepLep_eta = LepLep.Eta();

        MET_LepLep_deltaPhi = abs( LepLep_phi - MET_phi );
        if( MET_LepLep_deltaPhi > M_PI ) MET_LepLep_deltaPhi = 2*M_PI - MET_LepLep_deltaPhi;

        MET_LepLep_deltaPt = abs(LepLep_pt - MET_pt)/LepLep_pt;

        MET_LepLep_Mt = sqrt( 2 * LepLep_pt * MET_pt * ( 1 - cos( MET_LepLep_deltaPhi ) ) ) ;

    }

    if( get34 ){
        if( !get12 ) Get_LeadingAndTrailing_Lepton_Variables();
        Get_ThirdAndFourth_Lepton_Variables();

        LepLep_Lep3_M = -1;
        LepLep_Lep3_deltaR = -1;
        LepLep_Lep3_deltaPhi = -1;
        LepLep_Lep3_deltaPt = -1;
        MET_Lep3_deltaPhi = -1;
        MET_Lep3_Mt = -1;
        Lep3Lep4_deltaM = -1;
        Lep3Lep4_M = -1;
        Lep3Lep4_pt = -1;
        Lep3Lep4_phi = -1;
        Lep3Lep4_deltaR = -1;
        Lep3_pt = -1;
        Lep4_pt = -1;

        if( (RecoLepID > 30000) && (RecoLepID < 39999) ){
            TLorentzVector LepLep_Lep3;
            LepLep_Lep3 = LepLep + lep_3;
            LepLep_Lep3_M = LepLep_Lep3.M();
            LepLep_Lep3_deltaR = LepLep.DeltaR( -lep_3 );
            Lep3_pt = lep_3.Pt();
            float Lep3_phi = lep_3.Phi();
            float Lep3_eta = lep_3.Eta();

            LepLep_Lep3_deltaPhi = abs( LepLep_phi - Lep3_phi );
            if( LepLep_Lep3_deltaPhi > M_PI ) LepLep_Lep3_deltaPhi = 2*M_PI - LepLep_Lep3_deltaPhi;

            LepLep_Lep3_deltaPt = abs(LepLep_pt - Lep3_pt)/LepLep_pt;

            MET_Lep3_deltaPhi = abs( Lep3_phi - MET_JER_phi );
            if( MET_Lep3_deltaPhi > M_PI ) MET_Lep3_deltaPhi = 2*M_PI - MET_Lep3_deltaPhi;

            MET_Lep3_Mt = sqrt( 2 * Lep3_pt * MET_JER_pt * ( 1 - cos( MET_Lep3_deltaPhi ) ) ) ;

        }else if( (RecoLepID > 40000) && (RecoLepID < 49999) ){
            TLorentzVector Lep3Lep4;
            Lep3Lep4 = lep_3 + lep_4;
            Lep3Lep4_deltaM = abs( Lep3Lep4.M() - Z_pdg_mass );
            Lep3Lep4_M = Lep3Lep4.M();
            Lep3Lep4_pt = Lep3Lep4.Pt();
            Lep3Lep4_phi = Lep3Lep4.Phi();
            Lep3Lep4_deltaR = lep_3.DeltaR( lep_4 );
            Lep3_pt = lep_3.Pt();
            Lep4_pt = lep_4.Pt();
        }
    }

}
*/


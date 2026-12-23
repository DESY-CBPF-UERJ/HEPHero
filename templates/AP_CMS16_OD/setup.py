#--------------------------------------------------------------------------------------------------
# Dataset files
#--------------------------------------------------------------------------------------------------
selection = "Test"
analysis = "AP_CMS16_OD"
treeName = "Events"
LumiWeights = 1

analysis_parameters = { 
# JET
"JET_ETA_CUT                ": 2.4,
"JET_PT_CUT                 ": 30,      # GeV
"JET_ID_WP                  ": 6,       # 0-loose, 2-tight, 6-tightlepveto
"JET_PUID_WP                ": 7,       # 0-fail, 1-loose, 3-medium, 7-tight
"JET_BTAG_WP                ": 4,       # DeepJet: 0-loose, 1-medium, 2-tight; DeepCSV: 3-loose, 4-medium, 5-tight
"JET_LEP_DR_ISO_CUT         ": 0.4,
# ELECTRON
"ELECTRON_GAP_LOWER_CUT     ": 1.444,   # Lower absolute limit of barrel-endcap gap
"ELECTRON_GAP_UPPER_CUT     ": 1.566,   # Upper absolute limit of barrel-endcap gap
"ELECTRON_ETA_CUT           ": 2.5,
"ELECTRON_PT_CUT            ": 20,      # GeV
"ELECTRON_ID_WP             ": 4,       # 0-veto, 1-loose, 2-medium, 3-tight, 4-WP90iso, 5-WP80iso
# MUON
"MUON_ETA_CUT               ": 2.4,
"MUON_PT_CUT                ": 20,      # GeV
"MUON_ID_WP                 ": 1,       # 0-loose, 1-medium, 2-tight
"MUON_ISO_WP                ": 3,       # 0-none, 1-loose/looseID, 2-loose/mediumID, 3-tight/mediumID    
}

corrections = {  # 0-don't apply, 1-apply
"PILEUP_WGT                 ": 0,
"MET_XY_CORR                ": 0,
"JER_CORR                   ": 0,
"MUON_ROC_CORR              ": 0,
"PREFIRING_WGT              ": 0,
"ELECTRON_ID_WGT            ": 0,
"MUON_ID_WGT                ": 0,
"JET_PUID_WGT               ": 0,
"BTAG_WGT                   ": 0,      
}

lateral_systematics = { 
"CV":          [0,  1, [], []],   # [sys_source, sys_universe, processes_ID (empty -> all), subsources] 
}

vertical_systematics = {  # [sys_source, sys_universe, processes_ID (empty -> all), subsources]
#"JER":         [28,  2, [], []],
#"UncMET":      [29,  2, [], []],
#"Recoil":      [30,  6, ["02"], []],
#"JES":         [41,  2, [], ["Total"]],    
}


#--------------------------------------------------------------------------------------------------
# Jobs setup
#--------------------------------------------------------------------------------------------------
NumMaxEvents = -1
NumFilesPerJob_Data = 1   
NumFilesPerJob_Signal = 50 
NumFilesPerJob_Bkg = 5      


#--------------------------------------------------------------------------------------------------
# Dataset files
#--------------------------------------------------------------------------------------------------
periods = [
"1_16",
]

datasets = [
"Data_DoubleLep",
"Data_SingleLep",  
"Data_MET",
"Data_Tau",
"Data_SinglePhoton",
"Data_HTMHT",
"Data_JetHT",
"Signal_ggHToZZTo4L",
"Signal_VBF_HToZZTo4L",
"Signal_bbHToZaToLLChiChi",
"Signal_ZprimeToZinvH",    
"DY_M-50",
"DY_M-10to50",
"TTFullLep",
"TTSemiLep",
"TTFullHad",
"ST",
"VV_4L",
"VV_3L",
"VV_2L",
"VV_1L",
"VV_0L",
"VVV",
"TTVV",
"TTV_TZQ",
"WJetsToLNu",
"ZJetsToNuNu",   
"QCD",
"ZH",    
]


#--------------------------------------------------------------------------------------------------
# Metadata
#--------------------------------------------------------------------------------------------------
metadata = {       
"pileup_1_16                ": analysis+"/Metadata/POG/LUM/2016postVFP_UL/puWeights.json.gz",
"met_xy_1_16                ": analysis+"/Metadata/POG/JME/2016postVFP_UL/met.json.gz",
"electron_1_16              ": analysis+"/Metadata/POG/EGM/2016postVFP_UL/electron.json.gz",
"muon_1_16                  ": analysis+"/Metadata/POG/MUO/2016postVFP_UL/muon_Z.json.gz",
"btag_SF_1_16               ": analysis+"/Metadata/POG/BTV/2016postVFP_UL/btagging.json.gz",
"btag_eff_1_16              ": analysis+"/Metadata/btag_eff/DeepCSVMedium/2016postVFP.json",
"jet_puID_1_16              ": analysis+"/Metadata/POG/JME/2016postVFP_UL/jmar.json.gz",
"jet_veto_1_16              ": analysis+"/Metadata/POG/JME/2016postVFP_UL/jetvetomaps.json.gz",
"jerc_1_16                  ": analysis+"/Metadata/POG/JME/2016postVFP_UL/jet_jerc.json.gz",
"jer_smear_X_XX             ": analysis+"/Metadata/POG/JME/jer_smear.json.gz",
"mu_RoccoR_1_16             ": analysis+"/Metadata/mu_Rochester/RoccoR2016bUL.txt",
"ttbar_PDF_X_XX             ": analysis+"/Metadata/ttbar_reco/ttbar_pdfs_run2.json",
"ttbar_Res_X_XX             ": analysis+"/Metadata/ttbar_reco/ttbar_resolutions_run2.json",
"lumi_certificate_X_16      ": analysis+"/Metadata/certificates/Cert_271036-284044_13TeV_Legacy2016_Collisions16.json",     
}


"""
X -> Implement METXYCorr_Met_MetPhi using old approach
X -> Implement METXYCorr_Met_MetPhi using correctionlib
X -> Implement METCorrectionFromJER, ...
X -> Implement muon_roc_corr
X -> JERvariation()
-> Check if I have the b-tagging eff maps for medium and compare both algorithm
-> Muon raw pt should be used to get trigger eff. SFs (probably is wrong in the previous analysis)
"""


#--------------------------------------------------------------------------------------------------
# Plots
#--------------------------------------------------------------------------------------------------
Get_Image_in_EPS = 0
Get_Image_in_PNG = 1
Get_Image_in_PDF = 0

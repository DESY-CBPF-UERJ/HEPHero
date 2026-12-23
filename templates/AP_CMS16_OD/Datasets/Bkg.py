analysis = "AP_CMS16_OD"
nano_version = 'v9'

#--------------------------------------------------------------------------------------------------
# Production ID:
# 00-09(Data), 10-19(MC-signal), 20-98(MC-bkg), 99(private sample)
#
# Data taking interval (DTI):
# 2016 DTIs = 0(with "HIPM"/"APV")("pre-VFP"), 1(without "HIPM"/"APV")("pos-VFP")
#--------------------------------------------------------------------------------------------------

paths = {}
paths["1_16"] = analysis+'/Datasets/Files/bkg_16/dti_1/'+nano_version+'/'


# https://xsecdb-xsdb-official.app.cern.ch/
# Source[*] > > https://twiki.cern.ch/twiki/bin/viewauth/CMS/SummaryTable1G25ns
# Source[**] > > https://twiki.cern.ch/twiki/bin/view/LHCPhysics/LHCHWG
# Source[new1] > > https://twiki.cern.ch/twiki/bin/viewauth/CMS/StandardModelCrossSectionsat13TeV
# Source[new2] > > https://twiki.cern.ch/twiki/bin/view/LHCPhysics/TtbarNNLO
# Source[new3] > > https://twiki.cern.ch/twiki/bin/view/LHCPhysics/SingleTopRefXsec
# Source[higgs] > > https://twiki.cern.ch/twiki/bin/view/LHCPhysics/CERNYellowReportPageAt13TeV
b_ds_info = { # [DatasetName, Production ID, PROC_XSEC[pb], XSEC_UNC[pb], XSEC_Accuracy]
"DY_M-50": [
    ["DYJetsToLL_PtZ-0To3",                 '99',       6077.22,            122.45,             '[new1]NNLO'],
    ["DYJetsToLL_PtZ-3To50",                '99',       1414.0,             0,                  '[new1]NNLO*'],
    ["DYJetsToLL_PtZ-50To100",              '99',       378.97,             0,                  '[new1]NNLO*'],
    ["DYJetsToLL_PtZ-100To250",             '99',       93.1366,            0,                  '[new1]NNLO*'],
    ["DYJetsToLL_PtZ-250To400",             '99',       3.7093,             0,                  '[new1]NNLO*'],
    ["DYJetsToLL_PtZ-400To650",             '99',       0.5150,             0,                  '[new1]NNLO*'],
    ["DYJetsToLL_PtZ-650ToInf",             '99',       0.048934,           0,                  '[new1]NNLO*'],
],

"DY_M-10to50": [
    ["DYJetsToLL_M-10to50",                 '99',       15890.0,            122.45,             '[new1]NNLO'],
],    
    
"TTFullLep": [
    ["TTTo2L2Nu",                           '99',       88.51,              0,                  '[new2]NNLO+NNLL'],
],

"TTSemiLep": [
    ["TTToSemiLeptonic",                    '99',       366.29,             0,                  '[new2]NNLO+NNLL'],
],

"TTFullHad": [
    ["TTToHadronic",                        '99',       368.8,              0,                  '[new2]NNLO+NNLL'],
],    

"ST": [
    ["ST_tW_top",                           '99',       35.85,              (1.92,1.92),        '[new3]NLO'],
    ["ST_tW_antitop",                       '99',       35.85,              (1.92,1.92),        '[new3]NLO'],
    ["ST_t-channel_top",                    '99',       136.02,             (7.72,6.56),        '[new3]NLO'],
    ["ST_t-channel_antitop",                '99',       80.95,              (5.79,5.16),        '[new3]NLO'],
    ["ST_s-channel",                        '99',       10.32,              (0.20,0.18),        '[new3]NLO'],
],

"VV_4L": [
    ["ZZTo4L",                              '99',       1.4575,             0.00122,            'NLO*1.1->NNLO'],
    ["GluGluToContinToZZTo2e2mu",           '99',       0.0075739,          0,                  'unknown*2.3'],
    ["GluGluToContinToZZTo2e2tau",          '99',       0.0075739,          0,                  'unknown*2.3'],
    ["GluGluToContinToZZTo2mu2tau",         '99',       0.0075739,          0,                  'unknown*2.3'],
    ["GluGluToContinToZZTo4e",              '99',       0.003703,           0,                  'unknown*2.3'],
    ["GluGluToContinToZZTo4mu",             '99',       0.003703,           0,                  'unknown*2.3'],
    ["GluGluToContinToZZTo4tau",            '99',       0.003703,           0,                  'unknown*2.3'],
    ["ZGToLLG",                             '99',       55.48,              0,                  'NLO'],
],

"VV_3L": [
    ["WZTo3LNu",                            '99',       4.664,              0.004639,           'NLO'],
],

"VV_2L": [
    ["ZZTo2L2Nu",                           '99',       1.07118,            0.0009971,          'NLO*1.1->NNLO'],
    ["GluGluToContinToZZTo2e2nu",           '99',       0.040779,           0,                  'unknown*2.3'],
    ["GluGluToContinToZZTo2mu2nu",          '99',       0.040779,           0,                  'unknown*2.3'],
    ["WWTo2L2Nu",                           '99',       11.09,              0.00704,            'NLO'],
    ["ZZTo2Q2L",                            '99',       3.676,              0,                  'unknown'],
    ["WZTo2Q2L",                            '99',       6.565,              0.01984,            'NLO'],
],  

"VV_1L": [
    ["WZTo1L1Nu2Q",                         '99',       9.119,              0,                  'unknown'],
    ["WWTo1L1Nu2Q",                         '99',       51.65,              0,                  'unknown'],
], 
    
"VV_0L": [
    ["ZZTo2Nu2Q",                           '99',       4.545,              0,                  'unknown'],
    ["ZZTo4Q",                              '99',       3.262,              0,                  'unknown'],    
    ["WWTo4Q",                              '99',       51.03,              0,                  'unknown'],
],   

"VVV": [
    ["ZZZ",                                 '99',       0.01476,            2.5e-06,            'unknown'],
    ["WZZ",                                 '99',       0.05709,            6.213e-05,          'unknown'],
    ["WWZ",                                 '99',       0.1707,             0.0001757,          'unknown'],
    ["WWW",                                 '99',       0.2158,             0.0002479,          'unknown'],
], 
    
"TTVV": [
    ["TTWZ",                                '99',       0.002453,           1.623e-06,          'LO'],
    ["TTZZ",                                '99',       0.001386,           1.28e-06,           'LO'],
    ["TTWW",                                '99',       0.007003,           5.288e-06,          'LO'],
],   

"TTV_TZQ": [
    ["TTWJetsToLNu",                        '99',       0.2161,             0.0008017,          'unknown'],
    ["TTWJetsToQQ",                         '99',       0.4377,             0.001622,           'unknown'],
    ["TTZToQQ",                             '99',       0.5104,             0.000697,           'unknown'],
    ["TTZToNuNu",                           '99',       0.1476,             0.0001971,          'unknown'],
    ["TTZToLL_M-1to10",                     '99',       0.05324,            0.0001121,          'unknown'],
    ["tZq_ll",                              '99',       0.07561,            0.0002088,          'unknown'],
],   

"WJetsToLNu": [
    #["WJetsToLNu_0J",                       '99',       52780.0,            221.2,              'unknown'],
    #["WJetsToLNu_1J",                       '99',       8832.0,             162.2,              'unknown'],
    #["WJetsToLNu_2J",                       '99',       3276.0,             99.01,              'unknown'],
    ["WJetsToLNu_Pt-100To250",              '99',       733.1,              14.96,              'unknown'],
    ["WJetsToLNu_Pt-250To400",              '99',       27.92,              0.4906,             'unknown'],
    ["WJetsToLNu_Pt-400To600",              '99',       3.547,              0.05878,            'unknown'],
    ["WJetsToLNu_Pt-600ToInf",              '99',       0.5371,             0.008586,           'unknown'],
    ["WJetsToLNu",                          '99',       66680.0,            792.7,              'unknown'],
],                              
    
"ZJetsToNuNu": [
    ["ZJetsToNuNu_HT-100To200",             '99',       271.3,              0,                  'LO'],
    ["ZJetsToNuNu_HT-200To400",             '99',       72.69,              0,                  'LO'],
    ["ZJetsToNuNu_HT-400To600",             '99',       9.961,              0,                  'LO'],
    ["ZJetsToNuNu_HT-600To800",             '99',       2.425,              0,                  'LO'],
    ["ZJetsToNuNu_HT-800To1200",            '99',       1.076,              0,                  'LO'],
    ["ZJetsToNuNu_HT-1200To2500",           '99',       0.2474,             0,                  'LO'],
    ["ZJetsToNuNu_HT-2500ToInf",            '99',       0.005609,           0,                  'LO'],
    #["ZJetsToNuNu_Zpt-100to200",            '99',       5.002,              0,                  'LO'],
    #["ZJetsToNuNu_Zpt-200toInf",            '99',       0.7333,             0,                  'LO'],
],    

"QCD": [  
    ["QCD_HT50to100",                       '99',       186100000.0,        285.3,              'LO'],
    ["QCD_HT100to200",                      '99',       23630000.0,         1589000.0,          'LO'],
    ["QCD_HT200to300",                      '99',       1554000.0,          210000.0,           'LO'],
    ["QCD_HT300to500",                      '99',       323800.0,           14070.0,            'LO'],
    ["QCD_HT500to700",                      '99',       30280.0,            2966.0,             'LO'],
    ["QCD_HT700to1000",                     '99',       6392.0,             60.63,              'LO'],
    ["QCD_HT1000to1500",                    '99',       1118.0,             10.73,              'LO'],
    ["QCD_HT1500to2000",                    '99',       108.9,              1.009,              'LO'],
    ["QCD_HT2000toInf",                     '99',       21.93,              0.2125,             'LO'],   
],

"ZH": [ 
    ["ggZH_HToBB_ZToLL",                    '99',       0.007198305,        0,                  '0.1227*0.581*0.100974'],
    ["ggZH_HToBB_ZToNuNu",                  '99',       0.01425774,         0,                  '0.1227*0.581*0.20000'],
    ["ggZH_HToBB_ZToQQ",                    '99',       0.049838643,        0,                  '0.1227*0.581*0.69911'],
    ["ggZH_HToCC_ZToLL",                    '99',       0.000359296,        0,                  '0.1227*0.029*0.100974'],
    ["ggZH_HToCC_ZToNuNu",                  '99',       0.00071166,         0,                  '0.1227*0.029*0.20000'],
    ["ggZH_HToCC_ZToQQ",                    '99',       0.002487643,        0,                  '0.1227*0.029*0.69911'], 
    ["ZH_HToBB_ZToLL",                      '99',       0.044656479,        0,                  '0.7612*0.581*0.100974'],
    ["ZH_HToBB_ZToNuNu",                    '99',       0.08845144,         0,                  '0.7612*0.581*0.20000'],
    ["ZH_HToBB_ZToQQ",                      '99',       0.309186431,        0,                  '0.7612*0.581*0.69911'],
    ["ZH_HToCC_ZToLL",                      '99',       0.002228981,        0,                  '0.7612*0.029*0.100974'],
    ["ZH_HToCC_ZToNuNu",                    '99',       0.00441496,         0,                  '0.7612*0.029*0.20000'],
    ["ZH_HToCC_ZToQQ",                      '99',       0.015432713,        0,                  '0.7612*0.029*0.69911'],
],      
    
}


#----------------------------------------------------------------------------------------
# [DO NOT TOUCH THIS PART]
#----------------------------------------------------------------------------------------
b_ds = {}
for period in paths.keys():

    dti = period[0]
    year = period[-2:]

    for key in b_ds_info.keys():
        b_ds[key+"_"+period] = []
        for ds in b_ds_info[key]:
            list_temp = []
            list_temp.append(ds[0]+"_"+period)
            list_temp.append(ds[1]+year+dti)
            list_temp.append(paths[period]+ds[0]+".txt")
            list_temp.append(ds[2])
            list_temp.append(ds[3])
            b_ds[key+"_"+period].append(list_temp)


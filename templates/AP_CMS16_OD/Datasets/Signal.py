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
paths["1_16"] = analysis+'/Datasets/Files/signal_16/dti_1/'+nano_version+'/'


s_ds_info = { # [DatasetName, Production ID, PROC_XSEC[pb], XSEC_UNC[pb], XSEC_Accuracy]   
"Signal_ggHToZZTo4L": [
    ["Signal_ggHToZZTo4L_115",                '99',       33.39,          0.,                'NLO'],
    ["Signal_ggHToZZTo4L_120",                '99',       31.0,           0.,                'NLO'],
    ["Signal_ggHToZZTo4L_124",                '99',       29.28,          0.,                'NLO'],
    ["Signal_ggHToZZTo4L_125",                '99',       28.87,          0.,                'NLO'], 
    ["Signal_ggHToZZTo4L_126",                '99',       28.47,          0.,                'NLO'],
    ["Signal_ggHToZZTo4L_130",                '99',       26.95,          0.,                'NLO'],  
    ["Signal_ggHToZZTo4L_140",                '99',       23.68,          0.,                'NLO'],
    ["Signal_ggHToZZTo4L_150",                '99',       21.11,          0.,                'NLO'],  
    ["Signal_ggHToZZTo4L_160",                '99',       19.25,          0.,                'NLO'],
    ["Signal_ggHToZZTo4L_170",                '99',       17.13,          0.,                'NLO'], 
    ["Signal_ggHToZZTo4L_180",                '99',       15.61,          0.,                'NLO'],
    ["Signal_ggHToZZTo4L_190",                '99',       14.13,          0.,                'NLO'], 
    ["Signal_ggHToZZTo4L_200",                '99',       12.96,          0.,                'NLO'],   
],    
    
"Signal_VBF_HToZZTo4L": [
    ["Signal_VBF_HToZZTo4L_115",              '99',       4.269,          0.,                'NLO'],
    ["Signal_VBF_HToZZTo4L_120",              '99',       4.097,          0.,                'NLO'],
    ["Signal_VBF_HToZZTo4L_124",              '99',       3.966,          0.,                'NLO'],
    ["Signal_VBF_HToZZTo4L_125",              '99',       3.935,          0.,                'NLO'], 
    ["Signal_VBF_HToZZTo4L_126",              '99',       3.903,          0.,                'NLO'],
    ["Signal_VBF_HToZZTo4L_130",              '99',       3.745,          0.,                'NLO'],  
    ["Signal_VBF_HToZZTo4L_140",              '99',       3.5,            0.,                'NLO'],
    ["Signal_VBF_HToZZTo4L_150",              '99',       3.25,           0.,                'NLO'],  
    ["Signal_VBF_HToZZTo4L_160",              '99',       3.064,          0.,                'NLO'],
    ["Signal_VBF_HToZZTo4L_170",              '99',       2.861,          0.,                'NLO'], 
    ["Signal_VBF_HToZZTo4L_180",              '99',       2.702,          0.,                'NLO'],
    ["Signal_VBF_HToZZTo4L_190",              '99',       2.523,          0.,                'NLO'], 
    ["Signal_VBF_HToZZTo4L_200",              '99',       2.375,          0.,                'NLO'], 
],

"Signal_bbHToZaToLLChiChi": [  # tan_beta=11, sin_theta=0.35, y_chi=1 
    ["Signal_bbHToZaToLLChiChi_400_100",      '99',       0.038607,       0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_400_200",      '99',       0.021683,       0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_500_100",      '99',       0.019315,       0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_500_200",      '99',       0.015410,       0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_500_300",      '99',       0.0081873,      0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_600_100",      '99',       0.0096840,      0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_600_200",      '99',       0.0087358,      0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_600_300",      '99',       0.0067905,      0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_600_400",      '99',       0.0033101,      0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_800_100",      '99',       0.0027656,      0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_800_200",      '99',       0.0026761,      0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_800_300",      '99',       0.0025057,      0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_800_400",      '99',       0.0021718,      0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_800_600",      '99',       0.00068441,     0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_1000_100",     '99',       0.00088949,     0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_1000_200",     '99',       0.00087822,     0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_1000_300",     '99',       0.00085684,     0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_1000_400",     '99',       0.00081807,     0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_1000_600",     '99',       0.00063812,     0.,                'LO'],
    ["Signal_bbHToZaToLLChiChi_1000_800",     '99',       0.00018903,     0.,                'LO'],
],
    
"Signal_ZprimeToZinvH": [    
    ["Signal_ZprimeToZinvH_600",              '99',       22280.0,        0.,                'LO'],
    ["Signal_ZprimeToZinvH_800",              '99',       6855.0,         0.,                'LO'],
    ["Signal_ZprimeToZinvH_1000",             '99',       2990.0,         0.,                'LO'],
    ["Signal_ZprimeToZinvH_1200",             '99',       1518.0,         0.,                'LO'],
    ["Signal_ZprimeToZinvH_1400",             '99',       837.8,          0.,                'LO'],
    ["Signal_ZprimeToZinvH_1600",             '99',       490.9,          0.,                'LO'],
    ["Signal_ZprimeToZinvH_1800",             '99',       297.8,          0.,                'LO'],
    ["Signal_ZprimeToZinvH_2000",             '99',       185.4,          0.,                'LO'],
    ["Signal_ZprimeToZinvH_2500",             '99',       61.18,          0.,                'LO'],
    ["Signal_ZprimeToZinvH_3000",             '99',       21.39,          0.,                'LO'],
    ["Signal_ZprimeToZinvH_3500",             '99',       7.796,          0.,                'LO'],
    ["Signal_ZprimeToZinvH_4000",             '99',       2.957,          0.,                'LO'],
    ["Signal_ZprimeToZinvH_4500",             '99',       1.176,          0.,                'LO'],
    ["Signal_ZprimeToZinvH_5000",             '99',       0.5028,         0.,                'LO'],
    ["Signal_ZprimeToZinvH_5500",             '99',       0.2311,         0.,                'LO'],
    ["Signal_ZprimeToZinvH_6000",             '99',       0.1141,         0.,                'LO'],
    ["Signal_ZprimeToZinvH_7000",             '99',       0.03057,        0.,                'LO'],
    ["Signal_ZprimeToZinvH_8000",             '99',       0.007601,       0.,                'LO'],
],
    
}


#----------------------------------------------------------------------------------------
# [DO NOT TOUCH THIS PART]
#----------------------------------------------------------------------------------------
s_ds = {}
for period in paths.keys():
    
    dti = period[0]
    year = period[-2:]

    for key in s_ds_info.keys():
        s_ds[key+"_"+period] = []
        for ds in s_ds_info[key]:
            list_temp = []
            list_temp.append(ds[0]+"_"+period)
            list_temp.append(ds[1]+year+dti)
            list_temp.append(paths[period]+ds[0]+".txt")
            list_temp.append(ds[2])
            list_temp.append(ds[3])
            s_ds[key+"_"+period].append(list_temp)


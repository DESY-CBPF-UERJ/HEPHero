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
paths["1_16"] = analysis+'/Datasets/Files/data_16/'+nano_version+'/'


eras = {}
eras["1_16"] = ['G', 'H']


# https://twiki.cern.ch/twiki/bin/view/CMS/TWikiLUM
# https://twiki.cern.ch/twiki/bin/view/CMS/LumiRecommendationsRun2#SummaryTable
lumis = {} # [Luminosity[pb-1], Unc_total[%], Unc_uncorr[%], Unc_fullcorr[%]], Unc_fc1718[%]
lumis["tags"] = ["Luminosity", "Unc_total", "uncorr", "fullcorr"]
lumis["1_16"] = [16393.3805,    1.2,  1.0,  0.6]


d_ds_info = {}
d_ds_info["1_16"] = { # [DatasetName, Production ID]
"Data_DoubleLep": [
    ["Data_SingleElectron",      '99'],
    ["Data_SingleMuon",          '99'],
    ["Data_DoubleMuon",          '99'],
    ["Data_DoubleEG",            '99'],
    ["Data_MuonEG",              '99'],
],
"Data_SingleLep": [
    ["Data_SingleElectron",      '99'],
    ["Data_SingleMuon",          '99'],
],    
"Data_MET": [
    ["Data_MET",                 '99'],
],
"Data_Tau": [
    ["Data_Tau",                 '99'],
],
"Data_SinglePhoton": [
    ["Data_SinglePhoton",        '99'],
],
"Data_HTMHT": [
    ["Data_HTMHT",               '99'],
],
"Data_JetHT": [
    ["Data_JetHT",               '99'],
],
}


#----------------------------------------------------------------------------------------
# [DO NOT TOUCH THIS PART]
#----------------------------------------------------------------------------------------
d_ds = {}
for period in paths.keys():

    dti = period[0]
    year = period[-2:]

    for key in d_ds_info[period].keys():
        d_ds[key+"_"+period] = []
        for ds in d_ds_info[period][key]:
            for era in eras[period]:
                list_temp = []
                list_temp.append(ds[0]+"_"+era+"_"+period)
                list_temp.append(ds[1]+year+dti)
                list_temp.append(paths[period]+ds[0]+"_"+era+".txt")
                list_temp.append(None)
                list_temp.append(None)
                d_ds[key+"_"+period].append(list_temp)


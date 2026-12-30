#-------------------------------------------------------------------------------------
# [DO NOT TOUCH THIS PART]
#-------------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("-j", "--job", type=int, default=0)
parser.add_argument("--check", dest='check_flag', action='store_true')
parser.set_defaults(check_flag=False)
parser.add_argument("--clean", dest='clean_flag', action='store_true')
parser.set_defaults(clean_flag=False)
parser.add_argument("--clean_storage", dest='clean_storage_flag', action='store_true')
parser.set_defaults(clean_storage_flag=False)
parser.add_argument("--evaluate", dest='evaluate_flag', action='store_true')
parser.set_defaults(evaluate_flag=False)
parser.add_argument("--condor", dest='condor_flag', action='store_true')
parser.set_defaults(condor_flag=False)

args = parser.parse_args()

if sum(split_fractions) != 1.0:
    sys.exit("Error: Split fractions must sum to 1.")


#===============================================================================
# Classes and domains treatment
#===============================================================================
domain_inquiry_ids = [int(key.split("_")[1]) for key in classes.keys() if len(key.split("_")) >= 3]
domain_inquiry_ids = np.unique(domain_inquiry_ids)
domains = [dict() for i in range(len(domain_inquiry_ids))]
classes_temp = classes.copy()
for key in classes_temp.keys():
    if key[:6] == "Domain":
        domain_inquiry_id = int(key.split("_")[1])
        domains[domain_inquiry_id][key] = classes[key]
        del classes[key]
del classes_temp


#===============================================================================
# MODELS LIST
#===============================================================================
has_signal_list = False
N_signal_points = 1
Signal_class = None
for key in classes:
    if key.startswith("Signal"):
        Signal_class = key
        if key.startswith("Signal_samples"):
            has_signal_list = True
            N_signal_points = len(classes[key][0])
            break

model_parameters_list = tools.model_parameters(model_type, model_parameters)

loss_func_list = []
for loss in loss_func:
    if isinstance(loss,list):
        for il in range(len(loss)):
            if il == 0:
                loss_name = loss[il]
            else:
                loss_func_list.append(loss_name+"_"+str(loss[il]))
    else:
        loss_func_list.append(loss) 

modelName = []
model = []
i_job = 0
for i_signal in range(N_signal_points):
    for i_period in periods:
        for i_optimizer in optimizer:
            for i_loss_func in loss_func_list:
                for i_batch_size in batch_size:
                    for i_lr in learning_rate:
                        for i_model_param in model_parameters_list:
                            modelName.append(str(i_job)+"_"+model_type)
                            if N_signal_points == 1:
                                model.append([model_type] + [i_period] + [Signal_class] + [i_optimizer] + [i_loss_func] + [i_batch_size] + [i_lr] + [i_model_param])
                            else:
                                model.append([model_type] + [i_period] + [classes[Signal_class][0][i_signal]] + [i_optimizer] + [i_loss_func] + [i_batch_size] + [i_lr] + [i_model_param])
                            i_job += 1
                            #model[:][2] (Signal_class) is not used anywhere


#===============================================================================
# CHECK ARGUMENT
#===============================================================================
N = int(args.job)
if N == -1:
    print("")
    sys.exit("Number of jobs: " + str(len(model)))
if N == -2:
    for i in range(len(model)):
        print(str(i)+"  "+str(model[i])+",")
    sys.exit("")
if N <= -3:
    sys.exit(">> Enter an integer >= -1")
if N >= len(model):
    sys.exit("There are only " + str(len(model)) + " models")


N_signal = int(N/(len(model)/N_signal_points))
if N_signal_points == 1:
    signal_tag = Signal_class
else:
    signal_tag = classes[Signal_class][0][N_signal]


#===============================================================================
# SETUP ENVIRONMENT VARIABLES
#===============================================================================
user = os.environ.get("USER")
machines = os.environ.get("MACHINES")
hep_outpath = os.environ.get("HEP_OUTPATH")
redirector = os.environ.get("REDIRECTOR")
storage_redirector = os.environ.get("STORAGE_REDIRECTOR")
storage_user = os.environ.get("STORAGE_USER")


#===============================================================================
# Input and output setup
#===============================================================================
input_path = os.path.join('/cms/store/user/', storage_user, 'output', analysis, selection, 'datasets')

output_path = os.path.join(hep_outpath, analysis, selection, 'ML_output')
if not os.path.exists(output_path):
    os.makedirs(output_path)

if args.clean_flag:
    os.system("rm -rf " + os.path.join(output_path, model[N][1], library, tag, signal_tag))
    sys.exit()

if args.clean_storage_flag:
    if storage_redirector == "eosuser.cern.ch":
        storage_dir = "eos/user/" + storage_user[0] + "/" + storage_user + "/output"
    elif storage_redirector == "xrootd2.hepgrid.uerj.br:1094":
        storage_dir = "store/user/" + storage_user + "/output"
    os.system("env -i gfal-rm -r davs://"+storage_redirector+"/"+storage_dir+"/"+analysis+"/"+selection+"/ML_output/"+model[N][1]+"/"+library+"/"+tag+"/"+signal_tag)
    sys.exit()

ml_outpath = os.path.join(output_path, model[N][1])
if not os.path.exists(ml_outpath):
    os.makedirs(ml_outpath)

signal_outpath = os.path.join(ml_outpath, library, tag, signal_tag)
if not os.path.exists(signal_outpath):
    os.makedirs(signal_outpath)

plots_outpath = os.path.join(signal_outpath, "features")
if not os.path.exists(plots_outpath):
    os.makedirs(plots_outpath)

if not os.path.exists(os.path.join(signal_outpath, "models")):
    os.makedirs(os.path.join(signal_outpath, "models"))

model_outpath = os.path.join(signal_outpath, "models", modelName[int(args.job)])
if not os.path.exists(model_outpath):
    os.makedirs(model_outpath)

print('Results will be stored in ' + ml_outpath)


#===============================================================================
# EVALUATE MODELS
#===============================================================================
if args.evaluate_flag:
    for i_period in periods:
        print("==================================")
        print(i_period)
        print("==================================")
        print(" ")
        print(" ")
        tools.evaluate_models(i_period, library, tag, output_path, modelName, model, args.condor_flag)
    sys.exit()


#===============================================================================
import torch


variables = [scalar_variables[i][0] for i in range(len(scalar_variables))]
var_names = [scalar_variables[i][1] for i in range(len(scalar_variables))]
var_use = [scalar_variables[i][2] for i in range(len(scalar_variables))]
var_bins = [scalar_variables[i][3] if len(scalar_variables[i]) == 4 else None for i in range(len(scalar_variables))]

vec_variables = [vector_variables[i][0] for i in range(len(vector_variables))]
vec_var_names = [vector_variables[i][1] for i in range(len(vector_variables))]
vec_var_use = [vector_variables[i][2] for i in range(len(vector_variables))]


#===============================================================================
# Preprocessing input data (modify and stay)
#===============================================================================
if args.condor_flag:
    device = 'cpu'
if device == "cpu":
    print("Training will run on CPU.")
elif device == "cuda":
    if torch.cuda.is_available():
        print("Training will run on GPU:", torch.cuda.get_device_name(0))
    else:
        print("No GPU available. Training will run on CPU.")
        device = "cpu"


print("")
print("------------------------------------------------------------------------")
print("Preprocessing input data")
print("------------------------------------------------------------------------")
seed = 16

ds_full_train, ds_full_validation, ds_full_test, vec_full_train, vec_full_validation, vec_full_test, class_names, class_labels, class_colors, reweight_info = tools.get_sample(input_path, model[N][1], classes, N_signal, split_fractions, load_size_stat, 0, reweight_variables, features=variables+["evtWeight"], vec_features=vec_variables, verbose=True, normalization_method=normalization_method)

stat_values = tools.features_stat(model_type, ds_full_train, ds_full_validation, ds_full_test, vec_full_train, vec_full_validation, vec_full_test, variables, vec_variables, var_names, vec_var_names, var_use, vec_var_use, class_names, class_labels, class_colors, plots_outpath, parameters=model[N])

del ds_full_train, ds_full_validation, ds_full_test, vec_full_train, vec_full_validation, vec_full_test, class_names, class_labels, class_colors

if pca_transformation is not None:
    if pca_transformation == "standard":
        ds_full_train_pca, ds_full_validation_pca, ds_full_test_pca, vec_full_train_pca, vec_full_validation_pca, vec_full_test_pca, class_names_pca, class_labels_pca, class_colors_pca, reweight_info_pca = tools.get_sample(input_path, model[N][1], classes, N_signal, split_fractions, load_size_stat, 0, reweight_variables, features=variables+["evtWeight"], vec_features=vec_variables, verbose=True, normalization_method=normalization_method)
    elif pca_transformation == "custom":
        ds_full_train_pca, ds_full_validation_pca, ds_full_test_pca, vec_full_train_pca, vec_full_validation_pca, vec_full_test_pca, class_names_pca, class_labels_pca, class_colors_pca, reweight_info_pca = tools.get_sample(input_path, model[N][1], pca_custom_classes, N_signal, split_fractions, load_size_stat, 0, reweight_variables, features=variables+["evtWeight"], vec_features=vec_variables, verbose=True, normalization_method=normalization_method)

    pca_values = tools.features_pca(ds_full_train_pca, variables, var_names, var_use, stat_values, class_names_pca, class_labels_pca, class_colors_pca, plots_outpath)

    stat_values.update(pca_values)

    del ds_full_train_pca, ds_full_validation_pca, ds_full_test_pca, vec_full_train_pca, vec_full_validation_pca, vec_full_test_pca, class_names_pca, class_labels_pca, class_colors_pca

if args.check_flag:
    sys.exit()




#===============================================================================
# RUN TRAINING
#===============================================================================
print("")
print("------------------------------------------------------------------------")
print("Training")
print("------------------------------------------------------------------------")

start = time.time()


class_model, iteration, train_acc, validation_acc, train_loss, validation_loss, domains_train_acc, domains_validation_acc, domains_train_loss, domains_validation_loss, feature_score_info = tools.train_model(
    input_path,
    N_signal,
    split_fractions,
    load_size_training,
    model[N],
    variables,
    var_names,
    var_use,
    classes,
    reweight_info,
    domains = domains,
    n_iterations = num_max_iterations,
    mode = library,
    stat_values = stat_values,
    load_step_eval = load_step_eval,
    validation_interval = validation_interval,
    feature_info = feature_info,
    vec_variables=vec_variables,
    vec_var_names=vec_var_names,
    vec_var_use=vec_var_use,
    early_stopping=early_stopping,
    device=device,
    initial_model_path=initial_model_path,
    plots_outpath=plots_outpath
    )



if feature_info:
    #===============================================================================
    # SAVE FEATURE IMPORTANCE INFORMATION
    #===============================================================================
    features_score, features_score_unc, features_names = feature_score_info

    df_feature = pd.DataFrame(list(zip(features_score, features_score_unc, features_names)),columns=["Score", "Score_unc", "Feature_name"])
    df_feature = df_feature.sort_values("Score", ascending=False)
    df_feature.to_csv(os.path.join(model_outpath, 'features.csv'), index=False)

    nf = len(features_names)
    yf = 0.345*nf + 0.2
    #hf = 0.345*nf + 0.42
    fig1 = plt.figure(figsize=(9,yf))
    grid = [1, 1]
    gs1 = gs.GridSpec(grid[0], grid[1])

    ax1 = plt.subplot(gs1[0])
    y_pos = np.arange(nf)
    ax1.barh(y_pos, df_feature["Score"], xerr=df_feature["Score_unc"], align='center', color="lightsteelblue")
    ax1.set_ylim([-0.5,nf-0.5])
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_feature["Feature_name"], size=14)
    ax1.invert_yaxis()  # labels read top-to-bottom
    ax1.set_xlabel("Feature score", size=14, horizontalalignment='right', x=1.0)

    ax1.tick_params(which='major', length=8)
    ax1.tick_params(which='minor', length=4)
    ax1.xaxis.set_minor_locator(AutoMinorLocator())
    ax1.grid(which='major', axis='x', linewidth=0.2, linestyle='-', color='0.75')
    ax1.spines['bottom'].set_linewidth(1)
    ax1.spines['top'].set_linewidth(1)
    ax1.spines['left'].set_linewidth(1)
    ax1.spines['right'].set_linewidth(1)
    ax1.margins(x=0)
    ax1.legend(numpoints=1, ncol=1, prop={'size': 10.5}, frameon=False, loc='lower right')


    plt.subplots_adjust(left=0.22, bottom=0.5/yf, right=0.97, top=0.99, wspace=0.18, hspace=0.165)
    plt.savefig(os.path.join(model_outpath, "feature_importance.png"), dpi=400)
    plt.savefig(os.path.join(model_outpath, "feature_importance.pdf"))


#===============================================================================
# TRAINING INFORMATION
#===============================================================================
df_training = pd.DataFrame(list(zip(iteration, train_acc, validation_acc, train_loss, validation_loss)),columns=["iteration", "train_acc", "validation_acc", "train_loss", "validation_loss"])
df_training.to_csv(os.path.join(model_outpath, 'training.csv'), index=False)

min_loss = np.amin(validation_loss)
position = np.array(iteration[validation_loss == min_loss])[0]


for idom in range(len(domains)):
    plt.plot(iteration, train_acc, "-", color='red', label='Train (Class Accuracy)')
    plt.plot(iteration, validation_acc, "-", color='blue', label='Validation (Class Accuracy)')

#--------------------------------------------------------------------------------------------------
# Accuracy
#--------------------------------------------------------------------------------------------------
fig1 = plt.figure(figsize=(9,5))
grid = [1, 1]
gs1 = gs.GridSpec(grid[0], grid[1])

ax1 = plt.subplot(gs1[0])
plt.axvline(position, color='grey')
plt.plot(iteration, train_acc, "-", color='red', label='Train (Class Accuracy)')
plt.plot(iteration, validation_acc, "-", color='blue', label='Validation (Class Accuracy)')
plt.axhline(1, color='grey', linestyle='--')
ax1.set_xlabel("iterations", size=14, horizontalalignment='right', x=1.0)
ax1.set_ylabel("Accuracy", size=14, horizontalalignment='right', y=1.0)
ax1.tick_params(which='major', length=8)
ax1.tick_params(which='minor', length=4)
ax1.xaxis.set_minor_locator(AutoMinorLocator())
ax1.yaxis.set_minor_locator(AutoMinorLocator())
ax1.grid(which='major', axis='x', linewidth=0.2, linestyle='-', color='0.75')
ax1.grid(which='major', axis='y', linewidth=0.2, linestyle='-', color='0.75')
ax1.spines['bottom'].set_linewidth(1)
ax1.spines['top'].set_linewidth(1)
ax1.spines['left'].set_linewidth(1)
ax1.spines['right'].set_linewidth(1)
ax1.margins(x=0)
ax1.set_ylim([0,1])
ax1.legend(numpoints=1, ncol=1, prop={'size': 10.5}, frameon=False, loc='lower right')

plt.subplots_adjust(left=0.09, bottom=0.115, right=0.97, top=0.95, wspace=0.18, hspace=0.165)
plt.savefig(os.path.join(model_outpath, "training_acc.png"), dpi=400)
plt.savefig(os.path.join(model_outpath, "training_acc.pdf"))


for idom in range(len(domains)):
    fig1 = plt.figure(figsize=(9,5))
    grid = [1, 1]
    gs1 = gs.GridSpec(grid[0], grid[1])

    ax1 = plt.subplot(gs1[0])
    plt.axvline(position, color='grey')
    plt.plot(iteration, domains_train_acc[:,idom], "-", color='red', label='Train (Domain Accuracy)')
    plt.plot(iteration, domains_validation_acc[:,idom], "-", color='blue', label='Validation (Domain Accuracy)')
    plt.axhline(1, color='grey', linestyle='--')
    ax1.set_xlabel("iterations", size=14, horizontalalignment='right', x=1.0)
    ax1.set_ylabel("Accuracy", size=14, horizontalalignment='right', y=1.0)
    ax1.tick_params(which='major', length=8)
    ax1.tick_params(which='minor', length=4)
    ax1.xaxis.set_minor_locator(AutoMinorLocator())
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.grid(which='major', axis='x', linewidth=0.2, linestyle='-', color='0.75')
    ax1.grid(which='major', axis='y', linewidth=0.2, linestyle='-', color='0.75')
    ax1.spines['bottom'].set_linewidth(1)
    ax1.spines['top'].set_linewidth(1)
    ax1.spines['left'].set_linewidth(1)
    ax1.spines['right'].set_linewidth(1)
    ax1.margins(x=0)
    ax1.set_ylim([0,1])
    ax1.legend(numpoints=1, ncol=1, prop={'size': 10.5}, frameon=False, loc='lower right')

    plt.subplots_adjust(left=0.09, bottom=0.115, right=0.97, top=0.95, wspace=0.18, hspace=0.165)
    plt.savefig(os.path.join(model_outpath, "DI"+str(idom)+"_training_domain_acc.png"), dpi=400)
    plt.savefig(os.path.join(model_outpath, "DI"+str(idom)+"_training_domain_acc.pdf"))


#--------------------------------------------------------------------------------------------------
# Loss
#--------------------------------------------------------------------------------------------------
fig1 = plt.figure(figsize=(9,5))
grid = [1, 1]
gs1 = gs.GridSpec(grid[0], grid[1])

ax2 = plt.subplot(gs1[0])
plt.axvline(position, color='grey')
plt.plot(iteration, train_loss, "-", color='red', label='Train (Class Loss)')
plt.plot(iteration, validation_loss, "-", color='blue', label='Validation (Class Loss)')
#plt.yscale('log')
ax2.set_xlabel("iterations", size=14, horizontalalignment='right', x=1.0)
ax2.set_ylabel("Loss", size=14, horizontalalignment='right', y=1.0)
ax2.tick_params(which='major', length=8)
ax2.tick_params(which='minor', length=4)
ax2.xaxis.set_minor_locator(AutoMinorLocator())
ax2.yaxis.set_minor_locator(AutoMinorLocator())
ax2.grid(which='major', axis='x', linewidth=0.2, linestyle='-', color='0.75')
ax2.grid(which='major', axis='y', linewidth=0.2, linestyle='-', color='0.75')
ax2.spines['bottom'].set_linewidth(1)
ax2.spines['top'].set_linewidth(1)
ax2.spines['left'].set_linewidth(1)
ax2.spines['right'].set_linewidth(1)
ax2.margins(x=0)
ax2.margins(y=0.03)
ax2.legend(numpoints=1, ncol=1, prop={'size': 10.5}, frameon=False)

plt.subplots_adjust(left=0.09, bottom=0.115, right=0.97, top=0.95, wspace=0.18, hspace=0.165)
plt.savefig(os.path.join(model_outpath, "training_loss.png"), dpi=400)
plt.savefig(os.path.join(model_outpath, "training_loss.pdf"))


for idom in range(len(domains)):
    fig1 = plt.figure(figsize=(9,5))
    grid = [1, 1]
    gs1 = gs.GridSpec(grid[0], grid[1])

    ax2 = plt.subplot(gs1[0])
    plt.axvline(position, color='grey')
    plt.plot(iteration, domains_train_loss[:,idom], "-", color='red', label='Train (Domain Loss)')
    plt.plot(iteration, domains_validation_loss[:,idom], "-", color='blue', label='Validation (Domain Loss)')
    #plt.yscale('log')
    ax2.set_xlabel("iterations", size=14, horizontalalignment='right', x=1.0)
    ax2.set_ylabel("Loss", size=14, horizontalalignment='right', y=1.0)
    ax2.tick_params(which='major', length=8)
    ax2.tick_params(which='minor', length=4)
    ax2.xaxis.set_minor_locator(AutoMinorLocator())
    ax2.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.grid(which='major', axis='x', linewidth=0.2, linestyle='-', color='0.75')
    ax2.grid(which='major', axis='y', linewidth=0.2, linestyle='-', color='0.75')
    ax2.spines['bottom'].set_linewidth(1)
    ax2.spines['top'].set_linewidth(1)
    ax2.spines['left'].set_linewidth(1)
    ax2.spines['right'].set_linewidth(1)
    ax2.margins(x=0)
    ax2.margins(y=0.03)
    ax2.legend(numpoints=1, ncol=1, prop={'size': 10.5}, frameon=False)

    plt.subplots_adjust(left=0.09, bottom=0.115, right=0.97, top=0.95, wspace=0.18, hspace=0.165)
    plt.savefig(os.path.join(model_outpath, "DI"+str(idom)+"_training_domain_loss.png"), dpi=400)
    plt.savefig(os.path.join(model_outpath, "DI"+str(idom)+"_training_domain_loss.pdf"))


#--------------------------------------------------------------------------------------------------
# CHECK OVERTRAINING
#--------------------------------------------------------------------------------------------------
print("")
print("------------------------------------------------------------------------")
print("Preparing overtraining plots")
print("------------------------------------------------------------------------")
i_load = 0
ds_full_train, ds_full_validation, ds_full_test, vec_full_train, vec_full_validation, vec_full_test, class_names, class_labels, class_colors, reweight_info = tools.get_sample(input_path, model[N][1], classes, N_signal, split_fractions, load_size_check, i_load, reweight_info, features=variables+["evtWeight"], vec_features=vec_variables)

train_data = tools.process_data(model_type, ds_full_train, vec_full_train, variables, vec_variables, var_use, vec_var_use, stat_values, device, model[N])
test_data = tools.process_data(model_type, ds_full_test, vec_full_test, variables, vec_variables, var_use, vec_var_use, stat_values, device, model[N])

ds_full_train = pd.DataFrame.from_dict(ds_full_train)
ds_full_test = pd.DataFrame.from_dict(ds_full_test)

n_eval_train_steps = int(len(train_data[-1])/load_step_eval) + 1
n_eval_test_steps = int(len(test_data[-1])/load_step_eval) + 1

domain_batch_data_empty = []

class_model.eval()

train_class_pred = []
alpha = None
for i_eval in range(n_eval_train_steps):
    i_eval_output = tools.evaluate_model(model_type, train_data, class_model, i_eval, load_step_eval, None, None, stat_values, var_use, domain_batch_data_empty, alpha, device, mode="predict")
    if i_eval_output is None:
        continue
    else:
        i_train_class_pred = i_eval_output
    train_class_pred = train_class_pred + i_train_class_pred.tolist()
train_class_pred = np.array(train_class_pred)


test_class_pred = []
for i_eval in range(n_eval_test_steps):
    i_eval_output = tools.evaluate_model(model_type, test_data, class_model, i_eval, load_step_eval, None, None, stat_values, var_use, domain_batch_data_empty, alpha, device, mode="predict")
    if i_eval_output is None:
        continue
    else:
        i_test_class_pred = i_eval_output
    test_class_pred = test_class_pred + i_test_class_pred.tolist()
test_class_pred = np.array(test_class_pred)


if model[N][4] == "cce":
    n_outputs = len(classes)
    for i in range(n_outputs):
        pred_name = 'score_C'+str(i)
        ds_full_test[pred_name] = test_class_pred[:,i]
        ds_full_train[pred_name] = train_class_pred[:,i]
elif 'bce' in  model[N][4] or model[N][4] == "asimov" or model[N][4] == "ams":
    n_outputs = 1
    pred_name = 'score_C0'
    ds_full_test[pred_name] = test_class_pred[:,0]
    ds_full_train[pred_name] = train_class_pred[:,0]
elif model[N][4] == "mse":
    n_outputs = 0
    for i in range(len(variables)):
        if var_use[i] != "F":
            n_outputs += 1
    for i in range(n_outputs):
        pred_name = 'score_C'+str(i)
        ds_full_test[pred_name] = test_class_pred[:,i]
        ds_full_train[pred_name] = train_class_pred[:,i]

if len(classes) == 2:
    class_names.reverse()
    class_labels.reverse()
    class_colors.reverse()

for i in range(n_outputs):
    fig1 = plt.figure(figsize=(9,5))
    gs1 = gs.GridSpec(1,1)

    #==================================================
    ax1 = plt.subplot(gs1[0])
    #==================================================
    var = 'score_C'+str(i)
    bins = np.linspace(0,1,51)
    yTrain = []
    errTrain = []
    yTest = []
    errTest = []
    for ikey in range(len(class_names)):
        yH, errH = tools.step_plot( ax1, var, ds_full_train[ds_full_train["class"] == ikey], label=class_labels[ikey]+" (train)", color=class_colors[ikey], weight="statWeight", bins=bins, error=True, linestyle='dotted' )
        yTrain.append(yH)
        errTrain.append(errH)
        yH, errH = tools.step_plot( ax1, var, ds_full_test[ds_full_test["class"] == ikey], label=class_labels[ikey]+" (test)", color=class_colors[ikey], weight="statWeight", bins=bins, error=True )
        yTest.append(yH)
        errTest.append(errH)
    ax1.set_ylabel("Normalized to unity", size=14, horizontalalignment='right', y=1.0)
    if model[N][4] == "cce" or 'bce' in  model[N][4] or model[N][4] == "asimov" or model[N][4] == "ams":
        ax1.set_xlabel(class_names[i] + " score", size=14, horizontalalignment='right', x=1.0)
    else:
        ax1.set_xlabel("Score " + str(i), size=14, horizontalalignment='right', x=1.0)
    plt.yscale('log')
    ax1.set_ylim([1.E-6,1.])

    ax1.tick_params(which='major', length=8)
    ax1.tick_params(which='minor', length=4)
    ax1.xaxis.set_minor_locator(AutoMinorLocator())
    #ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax1.spines['bottom'].set_linewidth(1)
    ax1.spines['top'].set_linewidth(1)
    ax1.spines['left'].set_linewidth(1)
    ax1.spines['right'].set_linewidth(1)
    ax1.margins(x=0)
    ax1.legend(numpoints=1, ncol=1, prop={'size': 10.5}, frameon=False, loc='upper center')

    plt.subplots_adjust(left=0.09, bottom=0.115, right=0.97, top=0.95, wspace=0.18, hspace=0.165)
    plt.savefig(os.path.join(model_outpath, var + "_hist.png"), dpi=400)
    plt.savefig(os.path.join(model_outpath, var + "_hist.pdf"))


    if model[N][4] == "cce" or 'bce' in  model[N][4] or model[N][4] == "asimov" or model[N][4] == "ams":
        #----------------------------------------------------------------------
        # ROC
        #----------------------------------------------------------------------
        fig1 = plt.figure(figsize=(9,5))
        grid = [1, 1]
        gs1 = gs.GridSpec(grid[0], grid[1])
        #==================================================
        ax1 = plt.subplot(gs1[0])
        #==================================================
        var = 'score_C'+str(i)
        signal_train_roc = []
        signal_test_roc = []
        bkg_train_roc = []
        bkg_test_roc = []
        if len(classes) == 2:
            iclass = 1 - i
        else:
            iclass = i
        for ikey in range(len(class_names)):
            if ikey == iclass:
                signal_train_roc.append(ds_full_train[ds_full_train["class"] == ikey])
                signal_test_roc.append(ds_full_test[ds_full_test["class"] == ikey])
            else:
                bkg_train_roc.append(ds_full_train[ds_full_train["class"] == ikey])
                bkg_test_roc.append(ds_full_test[ds_full_test["class"] == ikey])
    
        ctr_train = tools.control( var, signal_train_roc, bkg_train_roc, weight="evtWeight", bins=np.linspace(0,1,1001) )
        ctr_train.roc_plot(label='ROC (train)', color='blue', linestyle="--", version=1)
        ctr_test = tools.control( var, signal_test_roc, bkg_test_roc, weight="evtWeight", bins=np.linspace(0,1,1001) )
        ctr_test.roc_plot(label='ROC (test)', color='blue', linestyle="-", version=1)
        plt.text(0.05, 0.1, r'$\mathrm{AUC}\ (\mathrm{test})$ = '+str(format(ctr_test.auc(), '.3f')))
    
        ax1.set_xlabel(r"Background rejection $(1-\epsilon_b)$", size=14, horizontalalignment='right', x=1.0)
        ax1.set_ylabel(r"Signal efficiency $(\epsilon_s)$", size=14, horizontalalignment='right', y=1.0)
        #plt.xscale('log')
        ax1.set_ylim([0,1])
        ax1.set_xlim([0,1])
    
        ax1.grid(which='major', axis='x', linewidth=0.2, linestyle='-', color='0.75')
        ax1.grid(which='major', axis='y', linewidth=0.2, linestyle='-', color='0.75')
        ax1.tick_params(which='major', length=8)
        ax1.tick_params(which='minor', length=4)
        ax1.xaxis.set_minor_locator(AutoMinorLocator())
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.spines['bottom'].set_linewidth(1)
        ax1.spines['top'].set_linewidth(1)
        ax1.spines['left'].set_linewidth(1)
        ax1.spines['right'].set_linewidth(1)
        ax1.margins(x=0)
        ax1.legend(numpoints=1, ncol=1, prop={'size': 10.5}, frameon=False, loc='lower center')
    
        plt.subplots_adjust(left=0.09, bottom=0.115, right=0.97, top=0.95, wspace=0.18, hspace=0.165)
        plt.savefig(os.path.join(model_outpath, var + "_roc.png"), dpi=400)
        plt.savefig(os.path.join(model_outpath, var + "_roc.pdf"))


        #----------------------------------------------------------------------
        # Signal Efficiency-Purity Product (SEPP)
        #----------------------------------------------------------------------
        fig1 = plt.figure(figsize=(9,5))
        grid = [1, 1]
        gs1 = gs.GridSpec(grid[0], grid[1])
        #==================================================
        ax1 = plt.subplot(gs1[0])
        #==================================================
        var = 'score_C'+str(i)
        signal_train_roc = []
        signal_test_roc = []
        bkg_train_roc = []
        bkg_test_roc = []
        if len(classes) == 2:
            iclass = 1 - i
        else:
            iclass = i
        for ikey in range(len(class_names)):
            if ikey == i:
                signal_train_roc.append(ds_full_train[ds_full_train["class"] == ikey])
                signal_test_roc.append(ds_full_test[ds_full_test["class"] == ikey])
            else:
                bkg_train_roc.append(ds_full_train[ds_full_train["class"] == ikey])
                bkg_test_roc.append(ds_full_test[ds_full_test["class"] == ikey])
    
        ctr_train = tools.control( var, signal_train_roc, bkg_train_roc, weight="statWeight", bins=np.linspace(0,1,1001) )
        ctr_train.sepp_plot(label='SEPP (train)', color='blue', linestyle="--")
        ctr_test = tools.control( var, signal_test_roc, bkg_test_roc, weight="statWeight", bins=np.linspace(0,1,1001) )
        ctr_test.sepp_plot(label='SEPP (test)', color='blue', linestyle="-")
        plt.text(0.05, 0.93, r'$\mathrm{SEPP}_\mathrm{max}\ (\mathrm{test})$ = '+str(format(ctr_test.sepp_max(), '.3f')))
    
        ax1.set_xlabel(r"Background rejection $(1-\epsilon_b)$", size=14, horizontalalignment='right', x=1.0)
        ax1.set_ylabel(r"Signal Efficiency-Purity Product (SEPP)", size=14, horizontalalignment='right', y=1.0)
        #plt.xscale('log')
        ax1.set_ylim([0.5,1])
        ax1.set_xlim([0,1])
    
        ax1.grid(which='major', axis='x', linewidth=0.2, linestyle='-', color='0.75')
        ax1.grid(which='major', axis='y', linewidth=0.2, linestyle='-', color='0.75')
        ax1.tick_params(which='major', length=8)
        ax1.tick_params(which='minor', length=4)
        ax1.xaxis.set_minor_locator(AutoMinorLocator())
        ax1.yaxis.set_minor_locator(AutoMinorLocator())
        ax1.spines['bottom'].set_linewidth(1)
        ax1.spines['top'].set_linewidth(1)
        ax1.spines['left'].set_linewidth(1)
        ax1.spines['right'].set_linewidth(1)
        ax1.margins(x=0)
        ax1.legend(numpoints=1, ncol=1, prop={'size': 10.5}, frameon=False, loc='lower center')
    
        plt.subplots_adjust(left=0.09, bottom=0.115, right=0.97, top=0.95, wspace=0.18, hspace=0.165)
        plt.savefig(os.path.join(model_outpath, var + "_sepp.png"), dpi=400)
        plt.savefig(os.path.join(model_outpath, var + "_sepp.pdf"))


#--------------------------------------------------------------------------------------------------
# CONFUSION MATRIX
#--------------------------------------------------------------------------------------------------
if model[N][4] == "cce":
    n_outputs = len(classes)
    full_test_predictions = []
    for i in range(n_outputs):
        pred_name = 'score_C'+str(i)
        full_test_predictions.append(ds_full_test[pred_name])
    full_test_predictions = np.array(full_test_predictions)
    full_test_predictions = np.transpose(full_test_predictions, axes=[1, 0])
    full_test_predictions = np.argmax(full_test_predictions, axis=1)
    ds_full_test["class_pred"] = full_test_predictions
    
    fig1 = plt.figure(figsize=(7,7))
    grid = [1, 1]
    gs1 = gs.GridSpec(grid[0], grid[1])
    #==================================================
    ax1 = plt.subplot(gs1[0])
    #==================================================
    tools.confusion_matrix_plot(ax1, ds_full_test["class"], ds_full_test["class_pred"], ds_full_test["evtWeight"], class_names)
    
    plt.subplots_adjust(left=0.25, bottom=0.20, right=0.97, top=0.95, wspace=0.18, hspace=0.165)
    plt.savefig(os.path.join(model_outpath, "confusion_matrix.png"), dpi=400)
    plt.savefig(os.path.join(model_outpath, "confusion_matrix.pdf"))

del ds_full_train, ds_full_test, vec_full_train, vec_full_test, class_names, class_labels, class_colors


#===============================================================================
# SAVE MODEL
#===============================================================================
tools.save_model(model_type, class_model, model_outpath, stat_values["dim"], device)


#===============================================================================
end = time.time()
hours = int((end - start)/3600)
minutes = int(((end - start)%3600)/60)
seconds = int(((end - start)%3600)%60)

print("")
print("-----------------------------------------------------------------------------------")
print("Total process duration: " + str(hours) + " hours " + str(minutes) + " minutes " + str(seconds) + " seconds")
print("-----------------------------------------------------------------------------------")
print("")
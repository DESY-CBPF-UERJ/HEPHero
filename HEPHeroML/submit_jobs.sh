#!/bin/bash
############################################################
# Help                                                     #
############################################################
Help()
{
   # Display Help
   echo "Syntax: ./submit_jobs.sh [-h|l] -f job_flavour -n number_of_jobs -t trainer"
   echo "options:"
   echo "h     Print this Help."
   echo "l     It will run the jobs locally."
   echo "f     Job flavour."
   echo "n     Number of models to train (jobs)."
   echo "t     trainer (python file with training setup)."
   echo
   echo "Options for job_flavour (maximum time to complete all jobs):"
   echo "espresso     = 20 minutes"
   echo "microcentury = 1 hour"
   echo "longlunch    = 2 hours"
   echo "workday      = 8 hours"
   echo "tomorrow     = 1 day"
   echo "testmatch    = 3 days"
   echo "nextweek     = 1 week"
}
############################################################
# Process the input options. Add options as needed.        #
############################################################
# Get the options
while getopts ":hlk:f:n:t:" option; do
   case $option in
      h) # display Help
         Help
         exit;;
     l) # run the jobs locally
         local=yes;;
     f) # job flavour
         flavour=\"$OPTARG\";;
     n) # number of jobs
         N_models=$OPTARG;;
     t) # trainer
         trainer=$OPTARG;;
     \?) # Invalid option
         echo "Error: Invalid option"
         exit;;
   esac
done

voms-proxy-init --voms cms

# Check if MACHINES variable exists then read
if [[ -z "${MACHINES}" ]]; then
  echo "MACHINES environment variable is undefined. Aborting script execution..."
  exit 1
else
  machines=${MACHINES}
fi

if [ $local ] && [ "$local" == "yes" ]; then
  echo "The output will be stored at ${HEP_OUTPATH}."
  storage_redirector=None
  storage_user=None
  storage_dir=None
else
  echo "The output will be stored in the user storage."
  storage_redirector=${STORAGE_REDIRECTOR}
  storage_user=${STORAGE_USER}
  storage_dir=store/user/${STORAGE_USER}
fi

if [ $local ] && [ "$local" == "yes" ]; then
    python $trainer --clean
    ijob=0
    while (( $ijob < $N_models ))
    do
      python $trainer -j $ijob
      ijob=$(( ijob+1 ))
    done
else
    cp ${trainer} ../../HEPHeroML
    cd ../../..
    tgzdir=$(pwd)
    rm HEPHeroML.tgz
    tar --exclude='HEPHero/HEPHeroML/condor' --exclude='HEPHero/HEPHeroML/examples' -zcf HEPHeroML.tgz HEPHero/HEPHeroML
    cd HEPHero/HEPHeroML

    Proxy_filename=x509up_u$(id -u)
    xrdcp -rf /tmp/x509up_u$(id -u) root://${storage_redirector}//${storage_dir}
    
    sed -i "s/.*Universe.*/Universe              = vanilla/" train.sub
    sed -i "s/.*accounting_group_user.*/accounting_group_user = ${USER}/" train.sub
    sed -i "s/.*accounting_group      =.*/accounting_group      = group_uerj/" train.sub
    sed -i "s/.*queue.*/queue ${N_models}/" train.sub
    sed -i "s~.*arguments.*~arguments             = \$(ProcId) ${machines} ${storage_redirector} ${storage_user} ${trainer} ${Proxy_filename} ${USER}~" train.sub
    sed -i "s/.*+JobFlavour.*/+JobFlavour = ${flavor}/" train.sub
    sed -i "s~.*transfer_input_files.*~transfer_input_files  = ${tgzdir}/HEPHeroML.tgz~" train.sub
    sed -i "s/.*should_transfer_files.*/should_transfer_files = YES/" train.sub

    xrdfs root://${storage_redirector}/ mkdir /${storage_dir}/output

    python $trainer --clean_storage
    condor_submit train.sub

    rm ${trainer}
    cd ..
fi


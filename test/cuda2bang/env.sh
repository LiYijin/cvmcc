if [ -z "${NEUWARE_HOME}" ]; then
  export NEUWARE_HOME=/usr/local/neuware
fi

export PATH=${NEUWARE_HOME}/bin:${PATH}
export LD_LIBRARY_PATH=${NEUWARE_HOME}/lib64:${LD_LIBRARY_PATH}

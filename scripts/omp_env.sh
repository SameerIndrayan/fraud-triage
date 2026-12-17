if [ "$(uname)" = "Darwin" ]; then  # linux xgboost-cpu uses system libgomp so only macos needs this
  sk_dylibs="$(python -c 'import os, sklearn; print(os.path.join(os.path.dirname(sklearn.__file__), ".dylibs"))')"  # sklearn wheel ships its own libomp here
  export DYLD_LIBRARY_PATH="${sk_dylibs}${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"  # xgboost wants @rpath/libomp.dylib from homebrew, dyld also checks this dir for it
fi

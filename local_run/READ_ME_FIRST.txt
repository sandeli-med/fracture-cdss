FRACTURE STUDY ON YOUR OWN COMPUTER (WINDOWS, NO GRAPHICS CARD NEEDED)
======================================================================

WHAT IT DOES
  It runs every experiment of the journal paper on this computer:
  EfficientNet-B0, ResNet-50 and VGG16, each trained 5 times (training seeds
  42 to 46), the classical baselines, the statistics, the external test on
  the 20,327 images of GRAZPEDWRI-DX and the Grad-CAM analysis.
  This takes several days on a laptop. 1_CHECK.bat measures your computer
  and prints its own estimate, part by part, before you start.

WHAT YOU NEED
  Windows 10 or 11 (64-bit), 16 GB of memory or more.
  25 GB of free disk space, not counting the two zip files. Unpacking the
  data takes 17 GB of it. Once the data are unpacked you can delete the two
  zip files, which gives 16 GB back.
  Internet for the first start only (Python packages 250 MB, ImageNet
  weights 650 MB).
  The two data sets:
    FracAtlas       about 340 MB   https://doi.org/10.6084/m9.figshare.22363012
    GRAZPEDWRI-DX   about 16 GB    https://www.kaggle.com/datasets/jasonroggy/grazpedwri-dx


STEPS
  1. Install Python 3.13 (once).
     Download and start:
        https://www.python.org/ftp/python/3.13.15/python-3.13.15-amd64.exe
     In the first window tick "Add python.exe to PATH", then click
     "Install Now".

  2. Unpack this package to C:\fracture
     Right-click the zip file, choose "Extract All...", type C:\fracture as
     the destination. You must then see the file C:\fracture\1_CHECK.bat
     Do not use the Desktop, Documents or a OneDrive folder.

  3. Put the two data sets into C:\fracture\data
     Either the two zip files as you downloaded them (they are unpacked for
     you), or the two folders if you unpacked them already. Folder names do
     not matter.

  4. Double-click 1_CHECK.bat
     If Windows shows "Windows protected your PC": click "More info", then
     "Run anyway".
     It installs the Python packages into C:\fracture\venv, runs the tests
     of the code, rehearses the whole study on small synthetic images,
     downloads the ImageNet weights, unpacks and reads the two data sets and
     measures the speed of the computer. 30 to 60 minutes, most of it for
     unpacking 16 GB.
     At the end it says READY or NOT READY and writes a small file
        check_for_claude_<date>_part1.zip
     NOT READY: send that file in the chat and wait for the answer.
     READY: go to step 5, and send the file in the chat as well. The
     external data set is not used during the first day of the run, so a
     remark on it reaches you in time.

  5. Double-click 2_RUN.bat and leave its window open.
     This is the study. See "DURING THE RUN
  Keep the charger connected and the lid open. The program asks Windows not
  to go to sleep, but closing the lid still suspends the computer.
  Set the Windows power mode to "Best performance" (Settings, System, Power
  and battery, Power mode). A laptop on "Balanced" can be much slower.
  Pause Windows updates (Settings, Windows Update, Pause updates),
  otherwise an automatic restart can interrupt the run.
  Put the laptop on a hard surface: it will be hot and the fan will be loud
  for the whole time. That is normal.
  You can use the computer for light work. It slows the run down.

  Do not click inside the window. On some versions of Windows a click
  holds the display back until you press Enter (the study itself goes on).

  The window shows one line per finished epoch. A VGG16 epoch can take 15
  to 45 minutes; after 15 minutes without news a line "still working" is
  printed.

  ORDER OF THE WORK
  1. The primary analysis: the three networks with training seed 42, the
     baselines, the statistics, the external test, Grad-CAM.
  2. Four further training seeds of EfficientNet-B0.
  3. Four further training seeds of ResNet-50.
  4. Four further training seeds of VGG16 (the longest part).
  A line starting with MILESTONE is printed at the end of each part.
  1_CHECK.bat prints how many hours each part takes on your computer.

  IF YOU CANNOT WAIT FOR THE END
  Part 1 must finish. After the first MILESTONE line you may stop for good
  at any time: press Ctrl+C and send the result files. The paper then
  states, for each network, how many training seeds were run. Decide by the
  time you have, not by the numbers on the screen.

  To stop: press Ctrl+C once (answer Y if Windows asks to terminate the
  batch job), or close the window.
  To continue after any stop, restart or power cut: double-click 2_RUN.bat
  again. Finished stages are not repeated, and an interrupted training
  continues after its last finished epoch, with the same result as an
  uninterrupted one.


IF SOMETHING GOES WRONG
  Every message on the screen is also saved in
     C:\fracture\check\console_log.txt            (1_CHECK.bat)
     C:\fracture\results\logs\local_console.txt   (2_RUN.bat)
  Send that file, or the check_for_claude zip, in the chat.

  "Python 3.13 (64-bit) was not found": do step 1, then start again.

  "DLL load failed" or "fbgemm.dll" when the packages are loaded: install
     https://aka.ms/vs/17/release/vc_redist.x64.exe
  restart the computer and start 1_CHECK.bat again.

  A download stops (packages or weights): start 1_CHECK.bat again. The
  weights download continues where it stopped.

  Not enough disk space: the message says how much is missing. The zip files
  in C:\fracture\data can be deleted as soon as the line "done. You may
  delete ..." was printed for them.

  To remove everything: delete the folder C:\fracture. Nothing is installed
  outside it (except Python itself).


WHAT THE RESULT FILES CONTAIN
  Numbers (metrics, predictions per image, training histories), logs, the
  figures, a few example radiographs with their Grad-CAM maps taken from the
  two public data sets, and the trained EfficientNet-B0 model. The other
  trained models stay in C:\fracture\results.


UPDATING TO A NEWER PACKAGE
  Extract the new zip file into the same folder (for example D:\fracture)
  and answer "Replace the files in the destination". The folders venv,
  weights, data, check and results are kept, so nothing is downloaded or
  unpacked again. Then double-click 1_CHECK.bat.

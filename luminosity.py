"""
authors: Daniel Downey, Simon Knapen
date: 2026-03-11
"""

import numpy as np
import pandas as pd
import scipy as sp
from scipy import integrate
from scipy import interpolate
from scipy.interpolate import interp1d
import re
import os
from openpmd_viewer import OpenPMDTimeSeries

class luminosity(object):
    """
    Class to handle luminosity-related operations.
    """

    # universal functions
    ##########################

    # COM energy
    def ECOM(self,E1,E2):
        return 2.0*np.sqrt(E1*E2)

    # rapidity of COM frame, for two particles with energies E1 and E2
    def Y_rap(self,E1,E2):
        return 0.5*np.log(E1/E2)

    # max rapidity of COM frame, with E COM energy
    def Y_max(self,M):
        return np.min([4,np.log(2*self.EbeamMax/M)]) # guard against Y = np.inf for M->0

    # function factory to side step late binding error
    def make_dLdMdY_fun(self,label):
        def dLdMdY_fun_temp(M,Y):
            E1 = 0.5*M*np.exp(Y)
            E2 = 0.5*M*np.exp(-Y)
            return 0.5*M*self.dLdE1dE2_fun[label]((E1,E2)) #  M/2 is jabobian 
        return dLdMdY_fun_temp

    # function factory to side step late binding error
    def make_dLdMdY_prob(self,label):
        """
    function factory to create a function that calculates the probability of Y being within a range [Y0, Y1] for a given M.
        """
        def dLdMdY_prob_temp(M,Y0,Y1):
            """
            Calculate the probability from interating from Y0 to Y1, for a given M.
            Returns 0 if Y0>Y1
            """
            if Y0 > Y1:
                return 0.0  # If the range is invalid, return 0
            if M < np.ceil(2.0*np.sqrt(self.EbeamMin*self.EbeamMax)):
                return 0.0  # If M is below this, no reliable rapidity distribution is available
            if M > self.ecom_max:
                return 0.0  # If M is above the maximum COM energy, something is wrong
            Ymax=self.Y_max(M)
            if Y0<-Ymax and Y1>Ymax:
                return 1.0  # If the range includes the full rapidity range, return 1.0
            elif Y0>Ymax or Y1<-Ymax:
                return 0.0 # If the range is outside the rapidity range, return 0.0
            else:

                # does the spectrum have a peak at -Ymax or Ymax?
                ## DD: build in ep vs pe protection for user input error
                primary_left=label[0]                   # primary particle on the left, e.g. 'e' for electron, 'p' for positron, 'g' for photon
                primary_right=label[1]                  # primary particle on the right, e.g. 'e' for electron, 'p' for positron, 'g' for photon
                parton_left=label.split('_')[-1][0]     # parton on the left, e.g. 'e' for electron, 'p' for positron, 'g' for photon
                parton_right=label.split('_')[-1][1]    # parton on the right, e.g. 'e' for electron, 'p' for positron, 'g' for photon

                if (primary_left == parton_left or primary_right == parton_right):
                    deltaY = self.delta_Y
                else:
                    deltaY = 0.0    # no peaks, so no need to avoid them

                # Calculate the integral of dLdMdY over the range [Y0, Y1]
                npoints = np.max([1000, int(np.floor(Ymax*5000))])
                Ylist = np.linspace(np.max([-Ymax+deltaY,Y0]), np.min([Ymax-deltaY,Y1]), npoints)
                dLdMdYtemp = np.array([self.dLdMdY_fun[label](M, Y) for Y in Ylist])
                dLdMdY_fun_vec = np.vectorize(self.dLdMdY_fun[label])
                dLdMdYtemp = dLdMdY_fun_vec(M, Ylist)
                denom = self.dLdM_fun[label](M)
                if denom == 0.0:
                    return 0.0  # Avoid division by zero
                Y_weight = sp.integrate.simpson(dLdMdYtemp, x=Ylist)/denom
                # if needed, add the weight of the delta function(s) at Ymax and -Ymax
                if (primary_left == parton_left and primary_right == parton_right): # peaks on both sides
                    peakweight= 0.5*(denom-self.Y_int_fun[label](M))/denom if denom != 0.0 else 0.0
                    if Y0 < -Ymax:
                        Y_weight += peakweight
                    if Y1 > Ymax:
                        Y_weight += peakweight
                elif (primary_left == parton_left and primary_right != parton_right): # peak on the right side
                    peakweight= (denom-self.Y_int_fun[label](M))/denom if denom != 0.0 else 0.0
                    if Y0 < -Ymax:
                        Y_weight += peakweight
                elif (primary_left != parton_left and primary_right == parton_right): # peak on the left side
                    peakweight= (denom-self.Y_int_fun[label](M))/denom if denom != 0.0 else 0.0
                    if Y1 > Ymax:
                        Y_weight += peakweight
                else: # no peaks
                    y_int = self.Y_int_fun[label](M)
                    if y_int == 0.0:
                        return 0.0  # Avoid division by zero
                    Y_weight=Y_weight*denom/ y_int #normalize against Y integral instead of dLdM
                if Y_weight>1.0:
                    print("WARNING: Y weight > 1.0, likely insufficient accuracy in low E part of 2D grid. Setting to 1.0")
                    Y_weight=1.0
                return Y_weight    
        return dLdMdY_prob_temp

    # Reading 1D lumi files
    def extract_Ecom_and_dLdE(self,filename):
        """
        Return 2 numpy arrays: 
        - the center-of-mass energy (in eV)
        - the luminosity spectrum (in m^-2.eV^-1)
        """
        if self.cain: #cain format
            converter = lambda s: float((s.decode() if isinstance(s, bytes) else s).replace('D', 'E'))

            E_com,dLdE=np.loadtxt(filename,skiprows=6, 
                                                usecols=(0,1),
                                                converters={i: converter for i in range(6)}, 
                                                unpack=True)
            E_com=E_com*self.evToGev # Convert from eV to GeV
            binsize=(E_com[1]-E_com[0])
            dLdE=dLdE*self.cm2topbinv*self.year/binsize
            return E_com, dLdE  # dLdE is in m^-2.eV^-1
    
        else:    # warp-x format
            with open(filename) as f:
                # First line: header, contains the energies
                line = f.readline()
                E_com = np.array( list(map( float, re.findall('=(.*?)\(', line) )) )
            data = np.loadtxt(filename)
            dLdE = data[1,2:] # Read the second line
            E_com=E_com*self.evToGev # Convert from eV to GeV
            dLdE=dLdE*self.topbinv/self.evToGev*self.colperyear # Convert from m^-2.eV^-1 to pb^-1/GeV/year
            return E_com, dLdE  # Convert from eV to GeV, pb^-1/year

    # Reading 2D lumi files
    def extract_dL_dE1_dE2(self,filename, iteration_nr=512):
        """
        Return 3 numpy arrays: 
        - the energy of species 1 (in GeV)
        - the energy of species 2 (in GeV)
        - the 2d luminosity spectrum d^2L/(dE1 dE2) (in pb^-1/GeV^2/year)
        """
        if self.cain: #cain format
            converter = lambda s: float((s.decode() if isinstance(s, bytes) else s).replace('D', 'E'))
            cain_data=np.loadtxt(filename,skiprows=4, 
                                                usecols=(0,1,2),
                                                converters={i: converter for i in range(6)})
            E1=np.unique(cain_data[:,0])*self.evToGev
            E2=np.unique(cain_data[:,1])*self.evToGev
            binsize=(E1[1]-E1[0])
            d2L_dE1_dE2 = cain_data[:, 2].reshape(len(E1), len(E2))*self.cm2topbinv*self.year/binsize**2
            return E1, E2, d2L_dE1_dE2
        
        else:    # warp-x format
         # Open the OpenPMD file
            series = OpenPMDTimeSeries(filename)
            try:
                d2L_dE1_dE2, info = series.get_field('d2L_dE1_dE2', iteration=iteration_nr)
            except Exception:
                d2L_dE1_dE2, info = series.get_field('data', iteration=iteration_nr)
            E1 = info.E1*self.evToGev  # Convert from eV to GeV
            E2 = info.E2*self.evToGev  # Convert from eV to GeV
            d2L_dE1_dE2 = d2L_dE1_dE2*self.topbinv/self.evToGev**2*self.colperyear # Convert from m^-2.eV^-2 to pb^-1/GeV^2/year
            return E1, E2, d2L_dE1_dE2
        

    def dLdM_spectra(self, initial_state):
        """
        Returns an interpolation function for the luminosity spectrum in rapidity space.

        Parameters:
            beam: str, the beam type (e.g. 'electron_electron_flat', 'electron_electron_round', 'electron_positron_flat', 'electron_positron_round')
            is1: str, e.g. 'ele', 'pos', 'pho' This is the initial state particle 1
            is2: str, e.g. 'ele', 'pos', 'pho' This is the initial state particle 2

        Returns:
            interp1d object or callable for the luminosity spectrum in rapidity space
        """
        # Validate initial_state
        if (
            not isinstance(initial_state, str)
            or len(initial_state) != 2
            or any(c not in {"e", "p", "g"} for c in initial_state)
        ):
            raise ValueError("initial_state must be a two-letter string with characters from 'e', 'p', and 'g'")
        beam_label = self.primary_beams
        #xvals = np.linspace(self.EbeamMin*2, self.ecom_max, int(((self.ecom_max-20)/self.bin_size)+1))
        # Compose possible labels
        is1 = initial_state[0]
        is2 = initial_state[1]

        label = f"{beam_label}_{is1}{is2}"
        if len(label.split('_')[-1]) != 2 or any(c not in {"e", "p", "g"} for c in label.split('_')[-1]):
            raise ValueError("label must be a two-letter combination of 'e', 'p', or 'g'")
        else:
            return self.dLdM_fun[label]

    def dLdMdY_spectra(self, initial_state, mass):
        """
        Returns an interpolation function for the luminosity spectrum in rapidity space.
        
        Parameters:
            beam: str, the beam type (e.g. 'electron_electron_flat', 'electron_electron_round', 'electron_positron_flat', 'electron_positron_round')
            is1: str, e.g. 'ele', 'pos', 'pho' This is the initial state particle 1
            is2: str, e.g. 'ele', 'pos', 'pho' This is the initial state particle 2

        Returns:
            interp1d object or callable for the luminosity spectrum in rapidity space
        """
        # Validate initial_state
        if (
            not isinstance(initial_state, str)
            or len(initial_state) != 2
            or any(c not in {"e", "p", "g"} for c in initial_state)
        ):
            raise ValueError("initial_state must be a two-letter string with characters from 'e', 'p', and 'g'")
        # Normalize beam label
        beam_label = self.primary_beams

        # Compose possible labels
        is1 = initial_state[0]
        is2 = initial_state[1]
        label = f"{beam_label}_{is1}{is2}"
        if len(label.split('_')[-1]) != 2 or any(c not in {"e", "p", "g"} for c in label.split('_')[-1]):
            raise ValueError("label must be a two-letter combination of 'e', 'p', or 'g'")
        else:
            return (lambda Y: self.dLdMdY_fun[label](mass, Y))

           
    def make_dLdM_fun_integrated(self,label):
        def dLdM_fun_integrated_temp(M):
            """
            Returns the integrated luminosity function for a given label.
            This is used to calculate the probability of a given mass in the Monte Carlo generation.
            """
            if label not in self.dLdM_fun_integrated:
                raise ValueError(f"Label {label} not found in dLdM_fun_integrated.")
            index = np.where(self.mc_grid == M)[0]
            if len(index) > 0:
                return self.dLdM_table_integrated[label][index[0]]
            else:
                return np.nan # return NaN if the requested mass is not in the provided madgraph grid
        return dLdM_fun_integrated_temp

    # SK where is this used? To be deleted, commented out for now
    def integrate_dLdM(self, df, process):
    #     """

    #     """
        if process[3:5] == self.primary_beams:
            integral = sp.integrate.simpson(df['events_per_GeV_' + process][df['ECOM']<=self.final_bin_ecom-(self.final_bin_width)],
                                            df['ECOM'][df['ECOM']<=self.final_bin_ecom-(self.final_bin_width)]) + np.max(df['events_per_GeV_' + process][df['ECOM']>self.final_bin_ecom-(self.final_bin_width)])
        else:
            integral = sp.integrate.simpson(df['events_per_GeV_' + process], df['ECOM'])
        return integral
        

    def __init__(self, collider):

        # Lumi_file_list is a list of the form [[lumi_filenname1,label1],[lumi_filenname2,label2],...]
        # where lumi_filename is the name of the file containing the luminosity data
        # and label is the label that will be used to identify the luminosity data in the pandas dataframe
        # default is to only read in most relevant files
        # 

        self.year = 3600*24*365
        self.cm2topbinv=1e-12*1e-24 # conversion factor from cm^-2 to pb^-1
        self.bin_size=collider.bin_size # GeV, this is the bin size for the M list. 10 is relatively quick and accurate
        self.mc_grid=collider.mc_grid # GeV, this is the grid for the monte carlo (madgraph) generation
        self.evToGev=collider.evToGev
        self.evToTeV=collider.evToTeV
        self.kevToGeV=collider.kevToGeV
        self.colperyear=collider.colperyear
        self.topbinv=collider.topbinv
        self.cain=collider.cain
        self.ecom_max=2*collider.EbeamMax
        self.EbeamMax=collider.EbeamMax # GeV # this is determinited dynamically later from the luminosity files, to avoid interpolation issues
        self.recalculate_Yint=collider.recalculate_Yint
        self.recalculate_dLdM_integrated=collider.recalculate_dLdM_integrated
        self.EbeamMin=-1.0 # GeV # this is determined dynamically later from the luminosity files, to avoid interpolation issues
        self.delta_Y=0.005 # we will integrate over [-Ymax+delta_Y, Ymax-delta_Y] to avoid the peaks at -Ymax and Ymax
        self.primary_beams = collider.primary_beams
        self.lumidir=collider.lumidir
        # SK: simplify this, the "round" and "flat" designations are redundant. We can also remove the "most relevant" option, the computational overhead we save is negligible.

        self.lumi_file_list=[]
        files=os.listdir(self.lumidir)
        if self.cain:
            for f in files:
                if f.endswith('lumi1D.txt'):
                    label=f.split('/')[-1]
                    label=label.replace("lumi1D.txt","")              
                    label=label.replace("positron","p")
                    label=label.replace("electron","e")
                    label=label.replace("photon","g")
                    label=self.primary_beams+"_"+label
                    self.lumi_file_list.append([f,label])
        else:    
            for f in files:
                if f.startswith("DiffLum_") and f.endswith('.txt'):
                    label="".join(f.split('.')[0].split('_')[-2:])
                    label=label.replace("pos1","p")
                    label=label.replace("pos2","p")
                    label=label.replace("ele1","e")
                    label=label.replace("ele2","e")
                    label=label.replace("pho1","g")
                    label=label.replace("pho2","g")
                    label=label.replace("ghighres","gg_highres") # legacy, to be deleted
                    label=self.primary_beams+"_"+label
                    self.lumi_file_list.append([f,label])
      

        # SK: deleted the obsolete ones
        self.dLdE1dE2_fun={}
        self.dLdMdY_fun={}
        self.dLdM_interp={}
        self.dLdM_fun={}
        self.dLdM_table_integrated={}
        self.dLdM_fun_integrated={}
        self.dLdMdY_prob={}
        self.Y_int_fun={}
        self.final_bin_width=0.0 # this is the last bin size, used to determine the final bin size for the luminosity spectra
        self.final_bin_ecom=0
        self.final_bin_dLdM=0

        # Pre-allocate arrays for integration to avoid repeated allocations
        # Use numpy vectorization for dLdMdYtemp calculation

        for f in self.lumi_file_list:
            # 1D luminosity functions
            E_com, dLdE = self.extract_Ecom_and_dLdE(self.lumidir+f[0])
            if collider.ecom_max > 0: # if ecom_max is set, shift the bins so that the last bin corresponds to ecom_max
                idx_closest_to_ecom_max = np.abs(E_com - self.ecom_max).argmin()
                E_com=E_com-np.ones(len(E_com))*(E_com[idx_closest_to_ecom_max]-self.ecom_max)
                E_com=E_com[:idx_closest_to_ecom_max+1] # drop bins above ecom_max
                dLdE=dLdE[:idx_closest_to_ecom_max+1] # drop bins above ecom_max
            if f[1][-2:] == self.primary_beams: # if the current luminosity file is the same as the primary beam, flag for peaks
                
                final_bin_index = np.max(np.where(dLdE != 0))
                self.final_bin_width = (E_com[final_bin_index]- E_com[final_bin_index-1])  # last bin size
                self.final_bin_ecom = E_com[final_bin_index]
                if self.ecom_max < 0: # if EbeamMax is not set, set it to the last bin
                    self.ecom_max=self.final_bin_ecom
                if (not self.mc_grid[-1]== self.final_bin_ecom):
                    print("WARNING: Last bin in madgraph Ecom grid does not correspond to max collider energy.")
                    print("This can lead to incorrect event rates due to delta function being missed.")
            self.dLdM_interp[f[1]]=sp.interpolate.interp1d(E_com, dLdE, 
                                                        kind='linear', 
                                                        fill_value=0.0, 
                                                        bounds_error=False)
            self.dLdM_fun[f[1]]=self.dLdM_interp[f[1]]
            
            # 2D luminosity functions, used to compute rapidity distributions
            if self.cain:
                f2dname=f[0].replace('1D','2D')
            else:
                f2dname=f[0].replace('.txt','').replace("DiffLum","DiffLum2d")    
            E1, E2, d2L_dE1_dE2 = self.extract_dL_dE1_dE2(self.lumidir+f2dname)
            if self.EbeamMax>0: # if EbeamMax is set, shift the bins so that the last bin corresponds to EbeamMax
                E1=E1-np.ones(len(E1))*(E1[-1]-self.EbeamMax) 
                E2=E2-np.ones(len(E2))*(E2[-1]-self.EbeamMax)
            if f[1][-2:] == self.primary_beams:
                if self.EbeamMax<0: # if EbeamMax is not set, set it to last bin
                    self.EbeamMax = E1[-1] # last bin in the 1D luminosity file
                # find the minimum energy, if not provided by user
                if self.EbeamMin<0:
                    self.EbeamMin=E1[0]
            # interpolated the 2D luminosity function
            self.dLdE1dE2_fun[f[1]]=sp.interpolate.RegularGridInterpolator((E1, E2),d2L_dE1_dE2,
                method='linear',
                bounds_error=False, 
                fill_value=0.0)
            # change of variable from E1,E2 to M,Y
            self.dLdMdY_fun[f[1]]=self.make_dLdMdY_fun(f[1]) # double differential luminosity sprectra


        for f in self.lumi_file_list:    
            # next, we integrate over Y without the peaks at -Ymax and Ymax
            # This will allow us to define a probability distribution of Y, given M
            # The peaks must be added in by hand in the form of a delta function, in the reweighter class
            # first check if the table is already there
            if self.cain:
                f2dname=f[0].replace('1D','2D')
                f2dnameint=self.lumidir+f2dname.replace("2D","2D_Y_int")
            else:
                f2dname=f[0].replace('.txt','').replace("DiffLum","DiffLum2d")       
                f2dnameint=self.lumidir+f2dname.replace("DiffLum2d","DiffLum2d_Y_int")+".txt"
            if os.path.isfile(f2dnameint) and self.recalculate_Yint==False:
                #print("Reading in "+f[1]+" Y integrals table from existing file")
                Mlist,Y_int_list=np.loadtxt(f2dnameint,skiprows=1,unpack=True)
            else:
                #print("Integrating "+f[1]+" over Y to get Y integrals table, I will write look up table to file for later use.")
                # Y distribution only available for M > 2*sqrt(EbeamMin*EbeamMax), so start at that value
                # rounded up to the nearest integer
                start = np.ceil(2.0*np.sqrt(self.EbeamMin*self.EbeamMax))
                Mlist = np.linspace(start, self.ecom_max, int(((self.ecom_max-start)/self.bin_size)+1))
                Y_int_list = np.zeros_like(Mlist)
                if f[1][-2:] == self.primary_beams:
                    delta_Y = self.delta_Y
                else:
                    delta_Y = 0.0    # no peaks, so no need to avoid them
                for i, M in enumerate(Mlist):
                    Ymax = self.Y_max(M)
                    npoints = np.max([100, int(np.floor(Ymax*500))])
                    Ylist = np.linspace(-Ymax+delta_Y, Ymax-delta_Y, npoints) # exclude peaks at -Ymax and Ymax
                    # Vectorized evaluation for speed
                    dLdMdYtemp = self.dLdMdY_fun[f[1]](M, Ylist)
                    # weight for one of the peaks at -Ymax and Ymax
                    Y_int_list[i] = sp.integrate.simpson(dLdMdYtemp, x=Ylist)
                np.savetxt(f2dnameint,np.column_stack((Mlist,Y_int_list)),
                       header='M (GeV), dL/dM (pb^-1) integrated over Y without peaks at -Ymax and Ymax. Do not use to calculate event rates!')
            self.Y_int_fun[f[1]] = sp.interpolate.interp1d(Mlist, Y_int_list, kind='linear', 
                                                                bounds_error=False, fill_value=0.0)
            self.dLdMdY_prob[f[1]]=self.make_dLdMdY_prob(f[1])

            # To improve accuracy, the dLdM function is integrated over the bin size set by the monte carlo grid
            # This is done by integrating the dLdM function over the range [M-bin_size, M]
            # The result is stored in dLdM_fun_integrated for later use when reweighing monte carlo events
            # This avoids that the same numerican integral is computed for each event.
            # The improved accuracy should only be relevant for COM energies very close to the max energy, 
            # where the luminosity spectra can be very steep.
            if self.cain:
                f2dnameint_integrated=self.lumidir+f[0].replace(".txt","_integrated.txt")
            else:
                f2dnameint_integrated=self.lumidir+f2dname.replace("DiffLum2d","DiffLum2d_dLdM")+"_integrated.txt"
            if os.path.isfile(f2dnameint_integrated) and self.recalculate_dLdM_integrated==False:
                #print("Reading in "+f[1]+" dLdM integrated table from existing file")
                Mlist,dLdMlist_integrated=np.loadtxt(f2dnameint_integrated,skiprows=1,unpack=True)
                self.dLdM_table_integrated[f[1]] = dLdMlist_integrated
            else:
                #print("Integrating "+f[1]+" over M to get dLdM integrated table, I will write look up table to file for later use.")
                dLdMlist_integrated = np.zeros_like(self.mc_grid)
                integrated_bin_size= self.mc_grid[1] - self.mc_grid[0] # this is bin size for the monte carlo (madgraph) grid
                for i, M in enumerate(self.mc_grid):
                    if i < len(self.mc_grid) - 1:
                        M_prime_list = np.linspace(M-0.5*integrated_bin_size, M+0.5*integrated_bin_size, 100)
                        dLdMtemp_integrated = self.dLdM_fun[f[1]](M_prime_list)
                        dLdMlist_integrated[i] = sp.integrate.simpson(dLdMtemp_integrated, x=M_prime_list)
                    else: # treat the last bin as a special case
                        if f[1][:2] == f[1][-2:]: # there is a peak at the end of the spectrum
                            # self.final_bin_width is the resolution of the WARP-X grid. treat last bin as a delta function
                            M_prime_list = np.linspace(M-integrated_bin_size, M-self.final_bin_width, 100) 
                            dLdMtemp_integrated = self.dLdM_fun[f[1]](M_prime_list)
                            # this is very important!!
                            # add in the delta function, and multiply with the WARP-X bin size, to get the luminosity in the last WARP-X bin
                            # It is CRITICAL that the last bin in the monte carlo grid corresponds to the same COM energy 
                            # as the last bin in the WARP-X grid
                            dLdMlist_integrated[i] = sp.integrate.simpson(dLdMtemp_integrated, x=M_prime_list)+self.dLdM_fun[f[1]](M)*self.final_bin_width
                        else: # no peak at the end of the spectrum, just integrate over the last bin
                            M_prime_list = np.linspace(M-0.5*integrated_bin_size, M, 100)
                            dLdMtemp_integrated = self.dLdM_fun[f[1]](M_prime_list)
                            dLdMlist_integrated[i] = sp.integrate.simpson(dLdMtemp_integrated, x=M_prime_list)      
                np.savetxt(f2dnameint_integrated,np.column_stack((self.mc_grid,dLdMlist_integrated)),
                           header='M (GeV), dL/dM (pb^-1)')
                self.dLdM_table_integrated[f[1]] = dLdMlist_integrated
            Mlist = self.mc_grid
            self.dLdM_fun_integrated[f[1]] = self.make_dLdM_fun_integrated(f[1])
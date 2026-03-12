"""
author: Daniel Downey
date: 2026-03-11
"""
import numpy as np
import pandas as pd
import scipy as sp
from scipy.interpolate import interp1d

class higgs(object):

    def __init__(self, collider):
        self.lumi = collider.lumi
        self.alpha = 1/132.5070   #collider.alpha
        self.mZ = collider.mZ
        self.mW = collider.mW
        self.mH = collider.mH
        self.GammaZ = collider.GammaZ
        self.Sw = collider.Sw
        self.Cw = collider.Cw
        self.GEV2_TO_PB = collider.GevToPb
        self.bin_size = collider.bin_size
        self.g = collider.g
        self.v = collider.v
        self._ep_vvhh_interp = None
        self._ee_eehh_interp = None

    @property
    def ep_vvhh_interp(self):
        if not hasattr(self, '_ep_vvhh_interp') or self._ep_vvhh_interp is None:
            vvhh_df = pd.read_csv('/home/downeyd/wakefield_package/ep_vvhh_xsec.csv')
            if 'ECOM' not in vvhh_df.columns or 'xsec' not in vvhh_df.columns:
                raise ValueError("vvhh_df must contain 'ECOM' and 'xsec' columns.")
            self._ep_vvhh_interp = interp1d(vvhh_df['ECOM'], vvhh_df['xsec'], 
                                      kind='linear', bounds_error=False, 
                                        fill_value="extrapolate")
        return self._ep_vvhh_interp

    @property
    def ee_eehh_interp(self):
        if not hasattr(self, '_ee_eehh_interp') or self._ee_eehh_interp is None:
            eehh_df = pd.read_csv('wakefield_package/ee_eehh_xsec.csv')
            if 'ECOM' not in eehh_df.columns or 'xsec' not in eehh_df.columns:
                raise ValueError("eehh_df must contain 'ECOM' and 'xsec' columns.")
            self._ee_eehh_interp = interp1d(eehh_df['ECOM'], eehh_df['xsec'], 
                                      kind='linear', bounds_error=False, 
                                        fill_value="extrapolate")
        return self._ee_eehh_interp

    def cross_section_ep_vvh(self, ecom):
        """
        Cross-section σ for
            e⁺e⁻ → νν̄H.
        "Heavy Higgs production at Future Colliders"
        G. Altarelli, B. Mele and F. Pitolli, Nucl. Phys. B287 (1987) 205
        Equation 30

        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        ecom = np.asarray(ecom)
        tau = self.mH**2 / ecom**2
        term1 = 1/(16*self.mW**2)
        term2 = (self.alpha/self.Sw)**3
        term3 = (1 + tau) * np.log(1/tau)-2+2*tau
        sigma = term1 * term2 * term3
        return sigma * self.GEV2_TO_PB

    def cross_section_ee_eeh(self, ecom):
        """
        Cross-section σ for
            e⁻e⁻ → e⁻e⁻H
        "Heavy Higgs production at Future Colliders"
        G. Altarelli, B. Mele and F. Pitolli, Nucl. Phys. B287 (1987) 205
        Equation 29

        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        ecom = np.asarray(ecom)
        term1 = (self.g**6)/(((4*np.pi)**3)*self.mZ**2*self.Cw**3)
        term2 = ((-0.25 + self.Sw)**2 + (0.25)**2)**2
        tau = self.mH**2 / ecom**2
        term3 = (1 + tau) * np.log(1/tau)-2+2*tau
        sigma = term1*term2*term3
        return sigma * self.GEV2_TO_PB

    def cross_section_pp_pph(self, ecom):
        """
        Cross-section σ for
            e⁺e⁺ → e⁺e⁺H
        "Heavy Higgs production at Future Colliders"
        G. Altarelli, B. Mele and F. Pitolli, Nucl. Phys. B287 (1987) 205
        Equation 29

        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        return self.cross_section_ee_eeh(ecom)

    def cross_section_ep_vvhh(self, ecom):
        """
        Cross-section σ for
            e⁺e⁻ → νν̄HH.
        Generated using madgraph5_aMC@NLO.

        Only accurate for ecom < 10000 GeV.

        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        return self.ep_vvhh_interp(np.asarray(ecom)).astype(float)

    def cross_section_ee_eehh(self, ecom):
        """
        Cross-section σ for
            e⁻e⁻ → e⁻e⁻HH.
        Generated using madgraph5_aMC@NLO.

        Only accurate for ecom < 10000 GeV.

        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        return self.ee_eehh_interp(np.asarray(ecom)).astype(float)

    def cross_section_pp_pphh(self, ecom):
        """
        Cross-section σ for
            e⁺e⁺ → e⁺e⁺HH.
        Generated using madgraph5_aMC@NLO.

        Only accurate for ecom < 10000 GeV.

        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        return self.cross_section_ee_eehh(ecom)

    def weight_ideal(self, df, lumilabel):
        """
        Helper function to calculate event weights for nr_events_per_gev.
        Assume that the detector is ideal, meaning it detects all events.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing the cross section and center of mass energy values.
        lumilabel : str
            Luminosity label that indicates the initial state and process.

        Returns
        ----------
        df : pd.DataFrame
            DataFrame with an additional column 'events_per_GeV_<lumilabel>' containing
            the number of events per GeV for the given luminosity label.
        """
        lumilabel_mod = '_'.join(lumilabel.split('_')[:-1])
        ecoms = df["ECOM"].values
        # Assume dLdM_fun returns a vectorized function
        weights = self.lumi.dLdM_fun[lumilabel_mod](ecoms) * df["xsec"].values
        df['events_per_GeV_'+lumilabel] = weights
        return df

    def xsec_table(self, process, ecom_max, step, ecom_table):
        """
        Generate a DataFrame containing the cross section values for a range of center-of-mass energies.
        
        Parameters
        ----------
        process : str
            Luminosity label that indicates the initial state and process.
        ecom_max : float
            Maximum center-of-mass energy [GeV]. If 0 or negative, uses the collider's maximum energy.
        step : int
            Step size for center-of-mass energy values. If 0, uses the collider's bin size.

        Returns
        ----------
        df : pd.DataFrame
            DataFrame containing the center-of-mass energy and cross section values.
        """
        if isinstance(ecom_table, (np.ndarray, list)) and len(ecom_table) > 0:
            ecom_values = ecom_table
        else:
            if ecom_max == 0 or ecom_max < 0:
                ecom_max = self.lumi.ecom_max
            bins = step if step != 0 else 1 # Change default from 1 if you like
            binsize = int(((ecom_max-(2 * self.mH))/bins)+1)
            ecom_values = np.linspace(2 * self.mH, ecom_max, binsize)
        # Use string matching, not set, for correct label selection
        if process.endswith('ep_vv~h') or process.endswith('ep_vvh'):
            xsec_values = self.cross_section_ep_vvh(ecom_values)
        elif process.endswith('ee_eeh'):
            xsec_values = self.cross_section_ee_eeh(ecom_values)
        elif process.endswith('pp_pph'):
            xsec_values = self.cross_section_pp_pph(ecom_values)
        elif process.endswith('ep_vv~hh') or process.endswith('ep_vvhh'):
            xsec_values = self.cross_section_ep_vvhh(ecom_values)
        elif process.endswith('ee_eehh'):
            xsec_values = self.cross_section_ee_eehh(ecom_values)
        elif process.endswith('pp_pphh'):
            xsec_values = self.cross_section_pp_pphh(ecom_values)
        else:
            raise ValueError("Unsupported process type: {}".format(process))
        df = pd.DataFrame({'ECOM': ecom_values, 'xsec': xsec_values, 'mhgs': self.mH})
        return df

    def nr_events_per_gev(self, process, step):
        """
        Calculate the number of events per GeV for a given luminosity label.

        Parameters
        ----------
        lumilabel : str
            Luminosity label that indicates the initial state and process.

        step : int
            Step size for center-of-mass energy values. If 0, uses the collider's bin size.
        
        Returns
        ----------
        df : pd.DataFrame
            DataFrame with an additional column 'events_per_GeV_<lumilabel>' containing
            the number of events per GeV for the given luminosity label.
        """
        df = self.xsec_table(process, ecom_max=0, step=step, ecom_table=[])
        df2 = df.copy()
        ll_split = process.split('_')
        labellumi = '_'.join(ll_split[:-2] + [ll_split[-2][::-1], ll_split[-1]])
        self.weight_ideal(df, process)
        if labellumi != process:
            df_2 = self.weight_ideal(df2, labellumi)
            df['events_per_GeV_' + process] += df_2['events_per_GeV_' + labellumi]
        return df

    def nr_events(self, process):
        """
        Calculate the number of events.

        Parameters
        ----------
        lumilabel : str
            Luminosity label that indicates the initial state and process.

        Returns
        ----------
        df : pd.DataFrame
            DataFrame containing the number of events.
        """
        df = self.nr_events_per_gev(process, step=0)
        integral = sp.integrate.simpson(df['events_per_GeV_' + process].values, df['ECOM'].values)
        summary_df = pd.DataFrame({
                'mhgs': [self.mH],
                'nr_events_' + process: [integral]
        })
        return summary_df
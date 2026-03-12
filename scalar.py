"""
author: Daniel Downey
date: 2026-03-11
"""
import numpy as np
import pandas as pd
import scipy as sp

class scalar(object):

    def __init__(self, collider):
        self.lumi = collider.lumi
        self.alpha = collider.alpha
        self.mZ = collider.mZ
        self.mW = collider.mW
        self.GammaZ = collider.GammaZ
        self.Sw = collider.Sw
        self.Cw = collider.Cw
        self.GEV2_TO_PB = collider.GevToPb
        self.bin_size = collider.bin_size
        self.g = collider.g
        self.v = collider.v

    def cross_section_ep_vvs(self, ecom, mphi, sin2_gamma):
        """
        Cross-section σ for
            e⁺e⁻ → νν̄S
        "Fusing Vectors into Scalars at High Energy Lepton Colliders"
        D. Buttazzo, D. Redigolo, F. Sala, and A. Tesi, JHEP 11 (2018) 144, arXiv:1807.04743 [hep-ph]
        Equation 16
        "Heavy Higgs production at Future Colliders"
        G. Altarelli, B. Mele and F. Pitolli, Nucl. Phys. B287 (1987) 205
        Equation 30

        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]
        mphi    : float or np.ndarray
            mass of scalar φ [GeV]
        sin2_gamma : float
            sin²(γ), mixing angle

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        ecom = np.asarray(ecom)
        mphi = np.asarray(mphi)
        sin2_gamma = np.asarray(sin2_gamma)
        if np.any(sin2_gamma < 0) or np.any(sin2_gamma > 1):
            raise ValueError("sin²(γ) must be between 0 and 1.")
        mask_zero = (sin2_gamma == 0)
        term1 = 2 * ((mphi**2 / ecom**2) - 1)
        term2 = ((mphi**2 / ecom**2) + 1) * np.log(ecom**2 / mphi**2)
        prefactor = (self.g**4) / (256 * np.pi**3 * self.v**2)
        sigma = sin2_gamma * prefactor * (term1 + term2)
        sigma = sigma * self.GEV2_TO_PB
        if np.isscalar(sigma):
            return 0.0 if mask_zero else sigma
        sigma = np.where(mask_zero, 0.0, sigma)
        return sigma

    def cross_section_ee_ees(self, ecom, mphi, sin2_gamma):
        """
        Cross-section σ for
            e⁻e⁻ → e⁻e⁻S
        "Heavy Higgs production at Future Colliders"
        G. Altarelli, B. Mele and F. Pitolli, Nucl. Phys. B287 (1987) 205
        Equation 29

        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]
        mphi    : float or np.ndarray
            mass of scalar φ [GeV]
        sin2_gamma : float
            sin²(γ), mixing angle

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        ecom = np.asarray(ecom)
        mphi = np.asarray(mphi)
        sin2_gamma = np.asarray(sin2_gamma)
        if np.any(sin2_gamma < 0) or np.any(sin2_gamma > 1):
            raise ValueError("sin²(γ) must be between 0 and 1.")
        mask_zero = (sin2_gamma == 0)
        term1 = (self.g**6)/(((4*np.pi)**3)*self.mZ**2*self.Cw**3)
        term2 = ((-0.25+self.Sw)**2+(1/16))**2
        tau = mphi**2 / ecom**2
        term3 = (1 + tau) * np.log(1/tau)-2+2*tau
        sigma = term1*term2*term3*sin2_gamma
        sigma = sigma * self.GEV2_TO_PB
        if np.isscalar(sigma):
            return 0.0 if mask_zero else sigma
        sigma = np.where(mask_zero, 0.0, sigma)
        return sigma

    def cross_section_pp_pps(self, ecom, mphi, sin2_gamma):
        """
        Cross-section σ for
            e⁺e⁺ → e⁺e⁺S
        "Heavy Higgs production at Future Colliders"
        G. Altarelli, B. Mele and F. Pitolli, Nucl. Phys. B287 (1987) 205
        Equation 29
            
        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]
        mphi    : float or np.ndarray
            mass of scalar φ [GeV]
        sin2_gamma : float
            sin²(γ), mixing angle

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        return self.cross_section_ee_ees(ecom, mphi, sin2_gamma)

    def cross_section_ep_vvss(self, ecom, mphi, lambda_HS):
        """
        
        HAS NOT BEEN VERIFIED USING MONTE CARLO YET

        Cross-section σ for
            e⁺e⁻ → νν̄SS
        "Fusing Vectors into Scalars at High Energy Lepton Colliders"
        D. Buttazzo, D. Redigolo, F. Sala, and A. Tesi, JHEP 11 (2018) 144, arXiv:1807.04743 [hep-ph]
        Equation 17

        Parameters
        ----------
        ecom    : float or np.ndarray
            centre-of-mass energy √s  [GeV]
        mphi    : float or np.ndarray
            mass of scalar φ [GeV]
        lambda_HS : float
            Higgs portal coupling λ_{HS}

        Returns
        ----------
        σ       : Cross section value (in picobarns)
        """
        ecom = np.asarray(ecom)
        mphi = np.asarray(mphi)
        lambda_HS = np.asarray(lambda_HS)
        mask_zero = (lambda_HS == 0)
        log_term = np.log(ecom**2 / mphi**2)
        prefactor = (self.g**4 * np.abs(lambda_HS)**2) / (49152 * np.pi**5 * mphi**2)
        correction = (mphi**2 / ecom**2) * (3 * log_term**2 + 18 - np.pi**2)
        sigma = prefactor * (log_term - 14/3 + correction)
        sigma = sigma * self.GEV2_TO_PB
        if np.isscalar(sigma):
            return 0.0 if mask_zero else sigma
        sigma = np.where(mask_zero, 0.0, sigma)
        return sigma

    def weight_ideal(self, df, lumilabel):
        """
        Helper function to calculate event weights for nr_events_per_gev.
        Assume that the detector is ideal, meaning it detects all events.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing the cross section and center of mass energy values for a specific scalar mass.
        lumilabel : str
            Luminosity label that indicates the initial state and process.

        Returns
        ----------
        df : pd.DataFrame
            DataFrame with an additional column 'events_per_GeV_<lumilabel>' containing
            the number of events per GeV for the given luminosity label.
        """
        lumilabel_mod = '_'.join(lumilabel.split('_')[:-1])
        dLdM_fun = self.lumi.dLdM_fun[lumilabel_mod]
        weights = dLdM_fun(df["ECOM"].values) * df["xsec"].values
        df['events_per_GeV_'+lumilabel] = weights
        return df

    def xsec_table(self, process, mphi, ecom_max, step, ecom_table, sin2_gamma=0, lambda_HS=0):
        """
        Generate a DataFrame containing the cross section values for a range of center-of-mass energies
        for a given scalar mass.
        
        Parameters
        ----------
        process : str
            Luminosity label that indicates the initial state and process.
        mphi : float
            Mass of the scalar φ [GeV].
        ecom_max : float
            Maximum center-of-mass energy [GeV]. If 0 or negative, uses the collider's maximum energy.
        step : int
            Step size for center-of-mass energy values. If 0, uses the collider's bin size.
        sin2_gamma : float, optional
            Sine squared of the mixing angle for scalars.
        lambda_HS : float, optional
            Higgs portal coupling for scalars.

        Returns
        ----------
        df : pd.DataFrame
            DataFrame containing the center-of-mass energy, cross section values for a specific scalar mass.
        """
        if isinstance(ecom_table, (np.ndarray, list)) and len(ecom_table) > 0:
            ecom_values = ecom_table
        else:
            if ecom_max == 0 or ecom_max < 0:
                ecom_max = self.lumi.ecom_max
            bins = step if step != 0 else 1 # Change default from 1 if you like
            binsize = int(((ecom_max-(2 * mphi))/bins)+1)
            ecom_values = np.linspace(2 * mphi, ecom_max, binsize)
        if mphi == 0:
            raise ValueError("Value of mphi must be greater than 0.")
        if set(process[-7:]) == set('ep_vv~s') or set(process[-6:]) == set('ep_vvs'):
            xsec_values = self.cross_section_ep_vvs(ecom_values, mphi, sin2_gamma)
        elif set(process[-6:]) == set('ee_ees'):
            xsec_values = self.cross_section_ee_ees(ecom_values, mphi, sin2_gamma)
        elif set(process[-6:]) == set('pp_pps'):
            xsec_values = self.cross_section_pp_pps(ecom_values, mphi, sin2_gamma)
        elif set(process[-8:]) == set('ep_vv~ss') or set(process[-7:]) == set('ep_vvss'):
            xsec_values = self.cross_section_ep_vvss(ecom_values, mphi, lambda_HS)
        else:
            raise ValueError("Unsupported process type: {}".format(process))
        df = pd.DataFrame({'ECOM': ecom_values, 'xsec': xsec_values, 'mphi': mphi})
        return df

    def nr_events_per_gev(self, process, mphi, step, sin2_gamma=0, lambda_HS=0):
        """
        Calculate the number of events per GeV for a given scalar mass and luminosity label.

        Parameters
        ----------
        lumilabel : str
            Luminosity label that indicates the initial state and process.
        mphi : float
            Mass of the scalar φ [GeV].
        step : int
            Step size for center-of-mass energy values. If 0, uses the collider's bin size.
        sin2_gamma : float, optional
            Sine squared of the mixing angle for scalars.
        lambda_HS : float, optional
            Higgs portal coupling for scalars.
        
        Returns
        ----------
        df : pd.DataFrame
            DataFrame with an additional column 'events_per_GeV_<lumilabel>' containing
            the number of events per GeV for the given luminosity label.
        """
        df = self.xsec_table(process, mphi, ecom_max=0, step=step, ecom_table=[], sin2_gamma=sin2_gamma, lambda_HS=lambda_HS)
        df2 = df.copy()
        ll_split = process.split('_')
        process_symmetry = '_'.join(ll_split[:-2] + [ll_split[-2][::-1], ll_split[-1]])
        self.weight_ideal(df, process)
        if process_symmetry != process:
            df_2 = self.weight_ideal(df2, process_symmetry)
            df['events_per_GeV_' + process] = df['events_per_GeV_' + process] + df_2['events_per_GeV_' + process_symmetry]
        return df

    def nr_events(self, process, mphi_vals, sin2_gamma=0, lambda_HS=0):
        """
        Calculate the number of events for a range of scalar masses.

        Parameters
        ----------
        lumilabel : str
            Luminosity label that indicates the initial state and process.
        mphi_vals : list or np.ndarray
            List or array of scalar masses [GeV].
        sin2_gamma : float, optional
            Sine squared of the mixing angle for scalars.
        lambda_HS : float, optional
            Higgs portal coupling for scalars.

        Returns
        ----------
        df : pd.DataFrame
            DataFrame containing the number of events for each scalar mass value.
        """
        mphi_vals = np.asarray(mphi_vals)
        results = []
        for mphi in mphi_vals:
            df = self.nr_events_per_gev(process, mphi, step=0, sin2_gamma=sin2_gamma, lambda_HS=lambda_HS)
            integral = sp.integrate.simpson(df['events_per_GeV_' + process].values, df['ECOM'].values)
            results.append(integral)
        out_df = pd.DataFrame({'mphi': mphi_vals, 'nr_events_' + process: results})
        return out_df

    def gen_mass_values(self, start=0, finish=0, step=50, lumilabel=''):
        """
        Helper function to generate a range of scalar masses for nr_events.

        Parameters
        ----------
        start : float, optional
            Starting mass value [GeV]. Default is 0.
        finish : float, optional
            Ending mass value [GeV].
        step : int, optional
            Step size for generating mass values. Best to use a multiple of the bin size. Default is 50.
        lumilabel : str, optional
            Luminosity label that indicates the initial state and process. Used to determine the maximum allowed
            finish value based on how many scalars are being produced.
        
        Returns
        ----------
        mphi_vals : np.ndarray
            Array of scalar masses [GeV] generated from start to finish with the specified step size
        """
        if step == 0:
            step = 50
        elif step < 0:
            step = -step
        if "ss" in lumilabel[-2:]:
            max_finish = self.lumi.ecom_max / 2.0
        elif "s" in lumilabel:
            max_finish = self.lumi.ecom_max
        if finish == 0:
            finish = max_finish
        elif finish > max_finish:
            print(f"Warning: finish value {finish} is greater than allowed maximum ({max_finish}). Setting finish to {max_finish}.")
            finish = max_finish
        elif finish < start:
            print(f"Warning: finish value {finish} is less than start value {start}. Setting finish to {max_finish}.")
            finish = max_finish
        if start < 0:
            print(f"Warning: start value {start} is less than 0. Setting start to 0.")
            start = 0
        mphi_vals = np.arange(start, finish + 1, step)
        return mphi_vals
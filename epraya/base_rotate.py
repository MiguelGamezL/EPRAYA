import io
import numpy as np
import scipy as sci
import scipy.constants as scic
import scipy.integrate as scii
import scipy.signal as scs
import scipy.constants as scc
from functools import cmp_to_key
from scipy.interpolate import CubicSpline as cubichers
from scipy.interpolate import interp1d
from typing import Union, Any, List
from dataclasses import dataclass, replace
from dataclasses import field as dcfield
import matplotlib.pyplot as plt
from ipywidgets import interact, widgets, Label
from ipywidgets import VBox, interactive_output, IntSlider,fixed, IntText, Dropdown, RadioButtons,interact_manual, Layout, Button, FloatText,Output, HBox
from IPython.display import display, Image
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, FigureCanvasAgg
from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
from matplotlib.ticker import FormatStrFormatter,EngFormatter
from pandas import DataFrame, concat, read_csv
import warnings
from copy import deepcopy
from numba import njit
from functools import partial
from scipy.optimize import least_squares as leasts
from scipy.stats import linregress
import concurrent.futures
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
import re
from itertools import product as iterproduct
from .base_cris import *
from .base_ham import *
from .base_powd import *
import matplotlib.cm as cm

def Nrotate(Hamer,Expe,phi=0):
    '''
    Shows the variation of the resonant fields in relation to the rotations of the sample by its z axis. Rotations are from 0 to 180 degrees and the inclination between the sample z axis and the lab z axis is defined by the user using the phi variable.
    
    Parameters
    ----------
    
    Hamer : Class
        Container for the hamiltonian parameters of the system.
    Expe : Class
        Container for the experimental conditions.
    phi : float
        Angle of inclination between the sample z axis and the lab z axis.
    
    Returns
    -------
    anglex : np.array
        List of the angles where the spectrum was calculated.
    fieldey : np.array
        Array of arrays of the resonant fields calculated for the different angles.
    intens
        Array of arrays of the spectrum intensity calculated for the different angles.
    
    Example
    -------
    >>> import epraya as epr¿
    >>> Ham,Exp,Vary=epr.Start()
    >>> Ham.S=1
    >>> Ham.I=1
    >>> Ham.Hpp=[10,15]
    >>> Ham.g=[2.2,2.4,2.2]
    >>> Ham.A=[500,250,500]
    >>> Ham.D=[600,100]
    >>> Exp.Points=4096
    >>> Exp.Frange=[0,500]
    >>> epr.Nrotate(Ham,Exp)
    (array([  0.,   0.,   0., ..., 180., 180., 180.], shape=(4887,)),
    array([309.49373398, 309.08035546, 308.63672174, ..., 303.06525967,
    286.79959859, 271.07709288], shape=(4887,)),
    array([5.53811424e-03, 0.00000000e+00, 2.66113213e-06, ...,
    5.52709115e-03, 0.00000000e+00, 3.30914362e-06], shape=(4887,)))
    
    .. image:: /_static/nrotate.png
       :alt: Plot of the Nrotate function
       :align: center
    '''
    Ham=deepcopy(Hamer)
    Exp=deepcopy(Expe)
    if Exp.Freq<=0:
        raise ValueError("Frequency can't be a negative or zero value")
    if Exp.Frange[0]<0:
        Exp.Frange[0]=0
        print("WARNING: A negative value has been used, changing it to zero.")
    if Exp.Frange[0]>=Exp.Frange[1]:
        raise ValueError("Field range can't be from higher to lower values.")
    Ham.D,Ham.A=np.asarray(Ham.D),np.asarray(Ham.A)
    Ham.Bk2,Ham.Bk4=np.asarray(Ham.Bk2),np.asarray(Ham.Bk4)
    Ham.Bk6,Ham.Q=np.asarray(Ham.Bk6),np.asarray(Ham.Q)
    slit,nlit,llit=PMsmi(Ham.I,Ham.S,Ham.L)
    Ham.A=Ham.A/1000
    Ham.D=Ham.D/1000
    Ham.Q=Ham.Q/1000
    Ham.Bk2=Ham.Bk2/1000
    Ham.Bk4=Ham.Bk4/1000
    Ham.Bk6=Ham.Bk6/1000
    dim=int(2*Ham.S+1)*int(2*Ham.I+1)*int(2*Ham.L+1)
    Ham=chaframe(Ham,Exp)
    sx,sy,sz=Pauli(Ham.S)
    ix,iy,iz=Pauli(Ham.I)
    isx=np.kron(sx,np.eye(int(2*Ham.I+1)))
    isx=np.kron(np.eye(int(2*Ham.L+1)),isx)
    isx=np.asarray(isx,dtype=np.complex128)
    isy=np.kron(sy,np.eye(int(2*Ham.I+1)))
    isy=np.kron(np.eye(int(2*Ham.L+1)),isy)
    isy=np.asarray(isy,dtype=np.complex128)
    isz=np.kron(sz,np.eye(int(2*Ham.I+1)))
    isz=np.kron(np.eye(int(2*Ham.L+1)),isz)
    isz=np.asarray(isz,dtype=np.complex128)
    #Transition rate for the intensity
    issx=Ham.g[0,0]*isx+Ham.g[0,1]*isy+Ham.g[0,2]*isz
    issy=Ham.g[1,0]*isx+Ham.g[1,1]*isy+Ham.g[1,2]*isz
    issz=Ham.g[2,0]*isx+Ham.g[2,1]*isy+Ham.g[2,2]*isz
    isx,isy,isz=issx,issy,issz
    E=Exp.Freq
    espac1=np.linspace(Exp.Frange[0],Exp.Frange[1],Exp.Points)
    beta=(scic.physical_constants["Bohr magneton"][0]/scic.physical_constants["Planck constant"][0])/1e12
    betan=(scic.physical_constants["nuclear magneton"][0]/scic.physical_constants["Planck constant"][0])/1e12
    h1=np.zeros((dim,dim),dtype='complex128')
    hzex=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[1,0,0],dim),dtype=np.complex128)
    hzey=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[0,1,0],dim),dtype=np.complex128)
    hzez=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[0,0,1],dim),dtype=np.complex128)
    if Ham.S>=1:
        h1=h1+Stevensrot(sx,sy,sz,Ham.S,Ham,dim,Exp)
    if Ham.L!=0:
        h1=h1+Lorbit(sx,sy,sz,Ham.lc,dim,Ham.L)
    if Ham.I!=0:
        h1=h1+Hfi(sx,sy,sz,ix,iy,iz,Ham.A,dim)
        nhzex=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[1,0,0]),dtype=complex)
        nhzey=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[0,1,0]),dtype=complex)
        nhzez=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[0,0,1]),dtype=complex)
        hzex-=nhzex
        hzey-=nhzey
        hzez-=nhzez
    if np.any(Ham.Q):
        h1=h1+Qii(ix,iy,iz,Ham.Q,dim)
    h1=np.asarray(h1,dtype=np.complex128)
    #Rotations
    direct=[]
    theta=np.linspace(0,180,181)
    phi=np.deg2rad(phi)
    theta=np.deg2rad(theta)
    for alfa in theta:
        nx=np.sin(alfa)*np.cos(phi)
        ny=np.sin(alfa)*np.sin(phi)
        nz=np.cos(alfa)
        nd=np.array([nx,ny,nz])
        nd=nd/np.linalg.norm(nd)
        direct.append(nd)
    fpoints=1000
    cpoints=400
    Blist1=np.linspace(Exp.Frange[0],Exp.Frange[1],cpoints)
    Blist2=np.linspace(Exp.Frange[0],Exp.Frange[1],fpoints)
    anglexva=[]
    fieldy=[]
    intval=[]
    for ang,ne in enumerate(direct):
        nx,ny,nz=ne
        Elist1,Vlist1,h2=Padaptarray(Blist1,h1,hzex,hzey,hzez,nx,ny,nz)
        #Elist1,Vlis1t=Pretrack(Elist1,Vlist1)
        splines=cubichers(Blist1,Elist1,axis=0)
        Elist2=splines(Blist2)
        refil,intfil=Nresina(Blist2,Blist1,Elist2,Vlist1,dim,Exp.Freq,isx,isy,isz,nx,ny,nz,Exp.Temperature,h2)
        if len(refil)>0:
            anglexva.extend([theta[ang]]*len(refil))
            fieldy.extend(refil)
            intval.extend(intfil)

    plt.figure(figsize=(8,6))
    threshold=0.3
    anglex=np.array(anglexva)*180/np.pi
    fieldey=np.array(fieldy)
    intens=np.array(intval)
    imax=np.max(intens)
    if imax>0:
        normit=intens/imax
    else:
        normit=intens
    formask=normit<=threshold
    forx=anglex[formask]
    fory=fieldey[formask]
    plt.scatter(fory,forx,s=0.5,color='black',alpha=0.1,label='Forbidden')
    allmask=normit>threshold
    allx=anglex[allmask]
    ally=fieldey[allmask]
    plt.scatter(ally,allx,s=1.0,color='black',alpha=0.8,label='Allowed')
    plt.ylabel(r'Angle $\theta$ ($^{\circ}$)',fontsize=14)
    plt.xlabel('Line position (mT)',fontsize=14)
    plt.ylim(0,180)
    plt.yticks(np.arange(0,181,30))
    plt.grid(True)
    plt.title(f'Rotation Map: S={Ham.S}, I={Ham.I} and {E=:.2f} GHz',fontsize=16)
    plt.show()
    return anglex,fieldey,intens

def Pot(espac2,enegria,vectors,resonants,curvebasis,lab,alabel,espac1,Ham,Mcolor):
      '''
      Plotting for the Ori function energy diagrams. 
      
      Parameters
      ----------
      
      espac2 : np.array
        Array of the magnetic field values to calculate the energy diagram.
      enegria : np.array
        Array of the energy values.
      vectors : np.array
        Eigen vectors of the hamiltonian
      resonants : dictionary
        Contains transition type and resonant fields information.
     curvebasis : np.array
         Array of the state configuration at high field.
      lab : dictionary
        Key of the dictionary of orientations of the energy diagrams.
      alabel : dictionary
        Orientation of the energy diagrams
      espac1 : np.array
        Array of the magnetic field values.  
      Ham : Class
        Container for the hamiltonian parameters of the system.
      Mcolor : Bool
        Bool value to follow with colors the change in the expectation value for |mS| near anticrossings.
      '''
      slit,nlit,llit,transitions=Msmi(Ham.I,Ham.S,Ham.L)
      if is_notebook():
          if Mcolor:
              import plotly.graph_objects as pgo
              import plotly.colors as pc
              graphe=pgo.Figure()
              elk=0
              poin,lev=enegria.shape
              pointlabels=np.zeros((poin,lev),dtype=int)
              for k in range(poin):
                  localbasis=Assingstatestobasis(Fieldframe(vectors[k],[alabel[lab][0],alabel[lab][1],alabel[lab][2]],Ham.S,Ham.I))
                  for elk in range(lev):
                      pointlabels[k,elk]=localbasis[elk]
              col=pc.sample_colorscale('Viridis',[k/(lev-1) for k in range(lev)])
              legended=set()
              for elk in range(lev):
                  accbasis=pointlabels[0,elk]
                  sstart=0
                  erfd=0
                  for k in range(1,poin):
                      changec=(pointlabels[k,elk]!=accbasis)
                      islast=(k==poin-1)
                      isfirst=(accbasis not in legended)
                      if changec or islast:
                          lasti=k+1
                          labelr=Getlabel(accbasis,slit,nlit,llit,Ham.L,Ham.I)
                          graphe.add_trace(pgo.Scatter(x=espac2[sstart:lasti],y=enegria[sstart:lasti,elk],mode='lines',line=dict(color=col[accbasis],width=2),name=labelr,showlegend=(accbasis not in legended),
                    legendgroup="En",legendgrouptitle_text=("Energies" if isfirst and erfd==0 else None)))
                          legended.add(accbasis)
                          erfd+=1
                          sstart=k
                          accbasis=pointlabels[k,elk]
              coel=pc.sample_colorscale('Jet',[k/(len(enegria[0])-1) for k in range(len(enegria[0]))])
              for r in resonants:
                fv=r['field']
                idi,idj=r['inx']
                eni=np.interp(fv,espac2,enegria[:,idi])
                enj=np.interp(fv,espac2,enegria[:,idj])
                if r['type']=='Allowed':
                    graphe.add_trace(pgo.Scatter(x=[fv,fv],y=[eni,enj],mode='markers+lines',line=dict(color=coel[idi]),name=f"Field: {fv:.2f} mT",legendgroup="Fir",
                legendgrouptitle_text="R. Fields",legend="legend2"))
                else:
                    graphe.add_trace(pgo.Scatter(x=[fv,fv],y=[eni,enj],mode='markers+lines',line=dict(color='gray'),name=f"Field: {fv:.2f} mT",legendgroup="Fi",
                legendgrouptitle_text="R. Fields",legend="legend2"))
              graphe.update_layout(
                title={'text':f'Energy VS Field: {lab} Orientation','xanchor':'center','yanchor':'auto','x':0.40, 'y':0.95,
                       'font': dict(family='Georgia', size=24,color='black')
                       },
                xaxis=dict(title='Field [mT]',showline=True,linecolor='black',mirror=True,linewidth=2,showgrid=True,gridcolor='black',range=[espac1[0],espac1[-1]+5])
                ,yaxis=dict(title='Energy [GHz]',showline=True,linecolor='black',mirror=True,linewidth=2,showgrid=True,gridcolor='black'),
                plot_bgcolor='white',
                width=1075,
                height=600,
                legend=dict(
                    x=1.02,y=1,xanchor='left',yanchor='top',bgcolor='rgba(0,0,0,0)'
                    ,groupclick="toggleitem"
                ),
                legend2=dict(
                    x=1.25,y=1,xanchor='left',yanchor='top',bgcolor='rgba(0,0,0,0)'
                    ,groupclick="toggleitem"
                ),
                margin=dict(l=50,r=250,b=50,t=70,pad=4),
                showlegend=True
              )
              upbutton=[
                  dict(label="All", method="update", args=[{"visible": [True]*len(graphe.data)}]),
                  dict(label="Fields", method="update", args=[{"visible": [trace.legendgroup!="Fi" for trace in graphe.data],}]),
                  dict(label="Energy", method="update", args=[{"visible": [trace.legendgroup=='En' for trace in graphe.data]}])
              ]
              graphe.update_layout(
    
                  updatemenus=[dict(
                      type="buttons", direction="up",
                      buttons=upbutton,
                      x=0.01, xanchor="auto", y=1, yanchor="auto"
                  )]
              )
              graphe.show()
          else:
              import plotly.graph_objects as pgo
              import plotly.colors as pc
              graphe=pgo.Figure()
              elk=0
              col=pc.sample_colorscale('Viridis',[k/(len(enegria[0])-1) for k in range(len(enegria[0]))])
              coel=pc.sample_colorscale('Jet',[k/(len(enegria[0])-1) for k in range(len(enegria[0]))])
              for elk in range(0,len(enegria[0])):
                basidx=curvebasis[elk]
                labelr=Getlabel(basidx,slit,nlit,llit,Ham.L,Ham.I)
                graphe.add_trace(pgo.Scatter(x=espac2,y=enegria[:,elk],mode='lines',line=dict(color=col[elk]),name=labelr,legendgroup="En",legendgrouptitle_text="Energies",legend="legend"))
              for r in resonants:
                fv=r['field']
                idi,idj=r['inx']
                eni=np.interp(fv,espac2,enegria[:,idi])
                enj=np.interp(fv,espac2,enegria[:,idj])
                if r['type']=='Allowed':
                    graphe.add_trace(pgo.Scatter(x=[fv,fv],y=[eni,enj],mode='markers+lines',line=dict(color=coel[idi]),name=f"Field: {fv:.2f} mT",legendgroup="Fir",
                legendgrouptitle_text="R. Fields",legend="legend2"))
                else:
                    graphe.add_trace(pgo.Scatter(x=[fv,fv],y=[eni,enj],mode='markers+lines',line=dict(color='gray'),name=f"Field: {fv:.2f} mT",legendgroup="Fi",
                legendgrouptitle_text="R. Fields",legend="legend2"))
              graphe.update_layout(
                title={'text':f'Energy VS Field: {lab} Orientation','xanchor':'center','yanchor':'auto','x':0.40, 'y':0.95,
                       'font': dict(family='Georgia', size=24,color='black')
                       },
                xaxis=dict(title='Field [mT]',showline=True,linecolor='black',mirror=True,linewidth=2,showgrid=True,gridcolor='black',range=[espac1[0],espac1[-1]+5])
                ,yaxis=dict(title='Energy [GHz]',showline=True,linecolor='black',mirror=True,linewidth=2,showgrid=True,gridcolor='black'),
                plot_bgcolor='white',
                width=1075,
                height=600,
                legend=dict(
                    x=1.02,y=1,xanchor='left',yanchor='top',bgcolor='rgba(0,0,0,0)'
                    ,groupclick="toggleitem"
                ),
                legend2=dict(
                    x=1.25,y=1,xanchor='left',yanchor='top',bgcolor='rgba(0,0,0,0)'
                    ,groupclick="toggleitem"
                ),
                margin=dict(l=50,r=250,b=50,t=70,pad=4),
                showlegend=True
              )
              upbutton=[
                  dict(label="All", method="update", args=[{"visible": [True]*len(graphe.data)}]),
                  dict(label="Fields", method="update", args=[{"visible": [trace.legendgroup!="Fi" for trace in graphe.data],}]),
                  dict(label="Energy", method="update", args=[{"visible": [trace.legendgroup=='En' for trace in graphe.data]}])
              ]
              graphe.update_layout(
    
                  updatemenus=[dict(
                      type="buttons", direction="up",
                      buttons=upbutton,
                      x=0.01, xanchor="auto", y=1, yanchor="auto"
                  )]
              )
              graphe.show()
      else:
        if Mcolor:
            fig,ax=plt.subplots(figsize=(12,6))
            poin,lev=enegria.shape
            pointlabels=np.zeros((poin,lev),dtype=int)
            for k in range(poin):
                localbasis=Assingstatestobasis(Fieldframe(vectors[k],[alabel[lab][0],alabel[lab][1],alabel[lab][2]],Ham.S,Ham.I))
                for elk in range(lev):
                    pointlabels[k,elk]=localbasis[elk]
            ax.set_xlim(Exp.Frange[0],Exp.Frange[1])
            ax.set_xlabel('Field [mT]',fontsize=14)
            ax.set_ylabel('Energy [GHz]',fontsize=14)
            ax.grid()
            
            cmap=plt.cm.viridis(np.linspace(0,1,lev))
            legended=set()
            energye=[]
            for elk in range(lev):
                accbasis=pointlabels[0,elk]
                sstart=0
                for k in range(1,poin):
                    changec=(pointlabels[k,elk]!=accbasis)
                    islast=(k==poin-1)
                    if changec or islast:
                        lasti=k+1
                        labelr=Getlabel(accbasis,slit,nlit,llit,Ham.L,Ham.I)
                        ere,=ax.plot(espac2[sstart:lasti],enegria[sstart:lasti,elk],color=cmap[accbasis],label=(labelr if accbasis not in legended else None))
                        if accbasis not in legended:
                            energye.append(ere)
                        legended.add(accbasis)
                        sstart=k
                        accbasis=pointlabels[k,elk]
            coljet=plt.cm.viridis(np.linspace(0,1,lev))
            fielde=[]
            for r in resonants:
                fv=r['field']
                idi,idj=r['inx']
                eni=np.interp(fv,espac2,enegria[:,idi])
                enj=np.interp(fv,espac2,enegria[:,idj])
                if r['type']=='Allowed':
                    line,=ax.plot([fv,fv],[eni,enj],color=coljet[idi],marker='o',markersize=4,linestyle='-',label=f"Field: {fv:.2f} mT")
                else:
                    line,=ax.plot([fv,fv],[eni,enj],color='gray',marker='o',markersize=4,linestyle='-',label=f"Field: {fv:.2f} mT")
                fielde.append(line)
    
            ax.set_title(f'Energy VS Field: {lab} Orientation', fontsize=18)
            ax.set_xlabel('Field [mT]')
            ax.set_ylabel('Energy [GHz]')
            ax.set_xlim(espac1[0],espac1[-1]+5)
            ax.grid(True,color='black',alpha=0.3,linestyle='-')
            leg1=ax.legend(handles=energye,title="Energies",bbox_to_anchor=(1.02, 1),loc='upper left')
            ax.add_artist(leg1)
            if fielde:
                ax.legend(handles=fielde,title="R. Fields",bbox_to_anchor=(1.22, 1),loc='upper left')
            plt.tight_layout()
            plt.show()
        else:
            fig,ax=plt.subplots(figsize=(12,6))
            numlevels=enegria.shape[1]
            colenergy=cm.viridis(np.linspace(0,1,numlevels))
            coljet=cm.jet(np.linspace(0,1,numlevels))
            energye=[]
            for elk in range(numlevels):
                basidx=curvebasis[elk]
                labelr=Getlabel(basidx,slit,nlit,llit,Ham.L,Ham.I)
                line,=ax.plot(espac2,enegria[:,elk],color=colenergy[elk],label=labelr)
                energye.append(line)
            fielde=[]
            for r in resonants:
                fv=r['field']
                idi,idj=r['inx']
                eni=np.interp(fv,espac2,enegria[:,idi])
                enj=np.interp(fv,espac2,enegria[:,idj])
                if r['type']=='Allowed':
                    line,=ax.plot([fv,fv],[eni,enj],color=coljet[idi],marker='o',markersize=4,linestyle='-',label=f"Field: {fv:.2f} mT")
                else:
                    line,=ax.plot([fv,fv],[eni,enj],color='gray',marker='o',markersize=4,linestyle='-',label=f"Field: {fv:.2f} mT")
                fielde.append(line)
    
            ax.set_title(f'Energy VS Field: {lab} Orientation', fontsize=18)
            ax.set_xlabel('Field [mT]')
            ax.set_ylabel('Energy [GHz]')
            ax.set_xlim(espac1[0],espac1[-1]+5)
            ax.grid(True,color='black',alpha=0.3,linestyle='-')
            leg1=ax.legend(handles=energye,title="Energies",bbox_to_anchor=(1.02, 1),loc='upper left')
            ax.add_artist(leg1)
            if fielde:
                ax.legend(handles=fielde,title="R. Fields",bbox_to_anchor=(1.22, 1),loc='upper left')
            plt.tight_layout()
            plt.show()
def Ori(Hamer,Expe,Mcolor=False):
    '''
    Creates the energy diagrams for orientations parallel to the X, Y and Z axis.
    
    Parameters
    ----------
    
    Hamer : Class
        Container for the hamiltonian parameters of the system.
    Expe : Class
        Container for the experimental conditions.
    Mcolor : Bool
        Bool value to follow with colors the change in the expectation value for |mS| near anticrossings.
        
    Example
    -------
    >>> import epraya as epr
    >>> Ham,Exp,Vary=epr.Start()
    >>> Ham.S=1
    >>> Ham.I=1
    >>> Ham.Hpp=[10,15]
    >>> Ham.g=[2.2,2.4,2.2]
    >>> Ham.A=[500,250,500]
    >>> Ham.D=[600,100]
    >>> Exp.Points=4096
    >>> Exp.Frange=[0,500]
    >>> epr.Ori(Ham,Exp)

    .. image:: /_static/orix.png
       :alt: Plot of the Orix function
       :align: center
       
    .. image:: /_static/oriy.png
       :alt: Plot of the Oriy function
       :align: center
       
    .. image:: /_static/oriz.png
       :alt: Plot of the Ori function
       :align: center
    '''
    Ham=deepcopy(Hamer)
    Exp=deepcopy(Expe)
    if Exp.Freq<=0:
        raise ValueError("Frequency can't be a negative or zero value")
    if Exp.Frange[0]<0:
        Exp.Frange[0]=0
        print("WARNING: A negative value has been used, changing it to zero.")
    if Exp.Frange[0]>=Exp.Frange[1]:
        raise ValueError("Field range can't be from higher to lower values.")
    Ham.D,Ham.A=np.asarray(Ham.D),np.asarray(Ham.A)
    Ham.Bk2,Ham.Bk4=np.asarray(Ham.Bk2),np.asarray(Ham.Bk4)
    Ham.Bk6,Ham.Q=np.asarray(Ham.Bk6),np.asarray(Ham.Q)
    slit,nlit,llit,transitions=Msmi(Ham.I,Ham.S,Ham.L)
    Ham.A=Ham.A/1000
    Ham.D=Ham.D/1000
    Ham.Q=Ham.Q/1000
    Ham.Bk2=Ham.Bk2/1000
    Ham.Bk4=Ham.Bk4/1000
    Ham.Bk6=Ham.Bk6/1000
    dim=int(2*Ham.S+1)*int(2*Ham.I+1)*int(2*Ham.L+1)
    Ham=chaframe(Ham,Exp)
    sx,sy,sz=Pauli(Ham.S)
    ix,iy,iz=Pauli(Ham.I)
    isx=np.kron(sx,np.eye(int(2*Ham.I+1)))
    isx=np.kron(np.eye(int(2*Ham.L+1)),isx)
    isx=np.asarray(isx,dtype=np.complex128)
    isy=np.kron(sy,np.eye(int(2*Ham.I+1)))
    isy=np.kron(np.eye(int(2*Ham.L+1)),isy)
    isy=np.asarray(isy,dtype=np.complex128)
    isz=np.kron(sz,np.eye(int(2*Ham.I+1)))
    isz=np.kron(np.eye(int(2*Ham.L+1)),isz)
    isz=np.asarray(isz,dtype=np.complex128)
    #Transition rate for the intensity
    issx=Ham.g[0,0]*isx+Ham.g[0,1]*isy+Ham.g[0,2]*isz
    issy=Ham.g[1,0]*isx+Ham.g[1,1]*isy+Ham.g[1,2]*isz
    issz=Ham.g[2,0]*isx+Ham.g[2,1]*isy+Ham.g[2,2]*isz
    isx,isy,isz=issx,issy,issz
    E=Exp.Freq
    espac1=np.linspace(Exp.Frange[0],Exp.Frange[1],Exp.Points)
    beta=(scic.physical_constants["Bohr magneton"][0]/scic.physical_constants["Planck constant"][0])/1e12
    betan=(scic.physical_constants["nuclear magneton"][0]/scic.physical_constants["Planck constant"][0])/1e12
    h1=np.zeros((dim,dim),dtype='complex128')
    hzex=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[1,0,0],dim),dtype=np.complex128)
    hzey=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[0,1,0],dim),dtype=np.complex128)
    hzez=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[0,0,1],dim),dtype=np.complex128)
    if Ham.S>=1:
        h1=h1+Stevensrot(sx,sy,sz,Ham.S,Ham,dim,Exp)
    if Ham.L!=0:
        h1=h1+Lorbit(sx,sy,sz,Ham.lc,dim,Ham.L)
    if Ham.I!=0:
        h1=h1+Hfi(sx,sy,sz,ix,iy,iz,Ham.A,dim)
        nhzex=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[1,0,0]),dtype=complex)
        nhzey=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[0,1,0]),dtype=complex)
        nhzez=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[0,0,1]),dtype=complex)
        hzex-=nhzex
        hzey-=nhzey
        hzez-=nhzez
    if np.any(Ham.Q):
        h1=h1+Qii(ix,iy,iz,Ham.Q,dim)
    h1=np.asarray(h1,dtype=np.complex128)
    fpoints=500
    Blist=np.linspace(Exp.Frange[0],Exp.Frange[1],fpoints)
    rfield=[]
    alabel={'X':(1,0,0,hzex),'Y':(0,1,0,hzey),'Z':(0,0,1,hzez)}
    for lab,(nx,ny,nz,hop) in alabel.items():
        Elist,Vlist,h2=Padaptarray(Blist,h1,hzex,hzey,hzez,nx,ny,nz)
        #Elist,Vlist=Pretrack(Elist,Vlist)
        maxvec=Vlist[-1]
        maxvec=Fieldframe(Vlist[-1],[nx,ny,nz],Ham.S,Ham.I)
        curvebasis=Assingstatestobasis(maxvec)
        resonants=[]
        for i in range(dim):
            for j in range(i+1,dim):
                diffv=np.abs(Elist[:,j]-Elist[:,i])-Exp.Freq
                for k in range(len(diffv)-1):
                    if (diffv[k]*diffv[k+1]<=0.0) and (diffv[k]!=diffv[k+1]):
                        def deltaE(b,i=i,j=j):
                            En=np.linalg.eigvalsh(h1+h2*b)
                            return En[j]-En[i]-Exp.Freq
                        try:
                            res=sci.optimize.brentq(deltaE,Blist[k],Blist[k+1],xtol=1e-9)
                        except ValueError:
                            t=-diffv[k]/(diffv[k+1]-diffv[k])
                            res=Blist[k]+(t*(Blist[k+1]-Blist[k]))
                        if res>Blist[0]+2:
                            Eres,Vres=np.linalg.eigh(h1+h2*res)
                            localbasis=Assingstatestobasis(Fieldframe(Vres,[nx,ny,nz],Ham.S,Ham.I))
                            basis1,basis2=localbasis[i],localbasis[j]
                            pair=tuple(sorted((basis1,basis2)))
                            ms1,ms2=slit[basis1],slit[basis2]
                            mi1,mi2=nlit[basis1],nlit[basis2]
                            dms=np.abs(ms1-ms2)
                            dmi=np.abs(mi1-mi2)
                            if np.isclose(dms,1) and np.isclose(dmi,0):
                                ttyp="Allowed"
                            elif np.isclose(dms,2):
                                ttyp="Forbidden (2)"
                            elif np.isclose(dms,3):
                                ttyp="Forbidden (3)"
                            elif not np.isclose(dmi,0):
                                ttyp="Forbidden (N)"
                            else:
                                ttyp="Forbidden"
                            #Transition probability with B1 perpendicular to B for the relevance of the resonant field
                            vi,vj=Vlist[k,:,i],Vlist[k,:,j]
                            T=np.array([vj.conj()@op@vi for op in (isx,isy,isz)])
                            prob=float(np.real(np.sum(np.abs(T)**2)-np.abs(nx*T[0]+ny*T[1]+nz*T[2])**2))
                            state1=Getlabel(basis1,slit,nlit,llit,Ham.L,Ham.I)
                            state2=Getlabel(basis2,slit,nlit,llit,Ham.L,Ham.I)
                            resonants.append({'field': res,'inx': (i, j),'bainx': (basis1,basis2),'type': ttyp,'transition': f"{state1} <-> {state2}", 'relevance': prob})
        #The resonant fields with prob over 1e-4*max are consider relevant
        if resonants:
            smax=max(r['relevance'] for r in resonants)
            resonants=[r for r in resonants if smax>0 and r['relevance']>=1e-4*smax]
        Pot(Blist,Elist,Vlist,resonants,curvebasis,lab,alabel,espac1,Ham,Mcolor)
        
def Spectre(Hamer,Expe,Mcolor=True,phi=0,orient='Z'):
    '''
    Plotting function for spectrum, energy diagram and angle variation. Three in one function for analysis of the resonant fields and their effects in the spectrum. Resonant fields are marked in the three plots with green lines.
    
    Parameters
    ----------
        
    Hamer : Class
        Container for the hamiltonian parameters of the system.
    Expe : Class
        Container for the experimental conditions.
    phi : float
        Angle of inclination between the sample z axis and the lab z axis.
    orient : str
        X, Y or Z orientation of the sample.
    Mcolor : Bool
        Bool value to follow with colors the change in the expectation value for |mS| near anticrossings.
    Returns
    -------
    
    espac1 : np.array
        Array of the magnetic field.
    espectotal : np.array
        Array of the counts of the spectrum.
    
    Example
    -------
    >>> import epraya as epr
    >>> Ham,Exp,Vary=epr.Start()
    >>> Ham.S=1
    >>> Ham.I=1
    >>> Ham.Hpp=[10,15]
    >>> Ham.g=[2.2,2.4,2.2]
    >>> Ham.A=[500,250,500]
    >>> Ham.D=[600,100]
    >>> Exp.Points=4096
    >>> Exp.Frange=[0,500]
    >>> epr.Spectre(Ham,Exp,phi=0)
    (array([0.00000000e+00, 1.22100122e-01, 2.44200244e-01, ...,
    4.99755800e+02, 4.99877900e+02, 5.00000000e+02], shape=(4096,)),
    array([ 6.67524538e-11,  6.73816040e-11,  6.79981823e-11, ...,
    -3.30499062e-21, -3.04059137e-21, -3.30499062e-21], shape=(4096,)))
    
    .. image:: /_static/spectre.png
       :alt: Plot of the Spectre function
       :align: center
    '''
    iwas,jwas,kwas,weight,hulk=Delaunay(Expe,Ham=Hamer)
    Ham=deepcopy(Hamer)
    Exp=deepcopy(Expe)
    #For powder samples using the method of the Delaunay triangles
    if Exp.Freq<=0:
        raise ValueError("Frequency can't be a negative or zero value")
    if Exp.Frange[0]<0:
        Exp.Frange[0]=0
        print("WARNING: A negative value has been used, changing it to zero.")
    if Exp.Frange[0]>=Exp.Frange[1]:
        raise ValueError("Field range can't be from higher to lower values.")
    Ham.D,Ham.A=np.asarray(Ham.D),np.asarray(Ham.A)
    Ham.Bk2,Ham.Bk4=np.asarray(Ham.Bk2),np.asarray(Ham.Bk4)
    Ham.Bk6,Ham.Q=np.asarray(Ham.Bk6),np.asarray(Ham.Q)
    Ham.A=Ham.A/1000
    Ham.D=Ham.D/1000
    Ham.Q=Ham.Q/1000
    Ham.Bk2=Ham.Bk2/1000
    Ham.Bk4=Ham.Bk4/1000
    Ham.Bk6=Ham.Bk6/1000
    Ham.Hpp[0],Ham.Hpp[1]=Ham.Hpp[0]/1.0,Ham.Hpp[1]/1.0
    if Ham.Hpp[0]==0.0 and Ham.Hpp[1]!=0.0:
        eta=1.0
    elif Ham.Hpp[0]!=0.0 and Ham.Hpp[1]==0.0:
        eta=0.0
    else:
        eta=Ham.eta
    dim=int(2*Ham.S+1)*int(2*Ham.I+1)*int(2*Ham.L+1)
    Ham=chaframe(Ham,Exp)
    sx,sy,sz=Pauli(Ham.S)
    ix,iy,iz=Pauli(Ham.I)
    isx=np.kron(sx,np.eye(int(2*Ham.I+1)))
    isx=np.kron(np.eye(int(2*Ham.L+1)),isx)
    isx=np.asarray(isx,dtype=np.complex128)
    isy=np.kron(sy,np.eye(int(2*Ham.I+1)))
    isy=np.kron(np.eye(int(2*Ham.L+1)),isy)
    isy=np.asarray(isy,dtype=np.complex128)
    isz=np.kron(sz,np.eye(int(2*Ham.I+1)))
    isz=np.kron(np.eye(int(2*Ham.L+1)),isz)
    isz=np.asarray(isz,dtype=np.complex128)
    #Transition rate for the intensity
    issx=Ham.g[0,0]*isx+Ham.g[0,1]*isy+Ham.g[0,2]*isz
    issy=Ham.g[1,0]*isx+Ham.g[1,1]*isy+Ham.g[1,2]*isz
    issz=Ham.g[2,0]*isx+Ham.g[2,1]*isy+Ham.g[2,2]*isz
    isx,isy,isz=issx,issy,issz
    E=Exp.Freq
    espac1=np.linspace(Exp.Frange[0],Exp.Frange[1],Exp.Points)
    beta=(scic.physical_constants["Bohr magneton"][0]/scic.physical_constants["Planck constant"][0])/1e12
    betan=(scic.physical_constants["nuclear magneton"][0]/scic.physical_constants["Planck constant"][0])/1e12
    h1=np.zeros((dim,dim),dtype='complex')
    
    hzex=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[1,0,0],dim),dtype=complex)
    hzey=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[0,1,0],dim),dtype=complex)
    hzez=np.asarray(beta*Hze(sx,sy,sz,Ham.g,[0,0,1],dim),dtype=complex)
    if Ham.S>=1:
        h1=h1+Stevensrot(sx,sy,sz,Ham.S,Ham,dim,Exp)
    if Ham.L!=0:
        h1=h1+Lorbit(sx,sy,sz,Ham.lc,dim,Ham.L)
    if Ham.I!=0:
        h1=h1+Hfi(sx,sy,sz,ix,iy,iz,Ham.A,dim)
        nhzex=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[1,0,0]),dtype=complex)
        nhzey=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[0,1,0]),dtype=complex)
        nhzez=np.asarray(betan*Nhze(Ham.I,ix,iy,iz,dim,Ham.Nucl,[0,0,1]),dtype=complex)
        hzex-=nhzex
        hzey-=nhzey
        hzez-=nhzez
    if np.any(Ham.Q):
        h1=h1+Qii(ix,iy,iz,Ham.Q,dim)

    h1=np.asarray(h1,dtype=complex)
    #Spectrum determination
    espectotal=np.zeros(Exp.Points)
    Blist1=np.linspace(Exp.Frange[0],Exp.Frange[1],500)
    Blist2=np.linspace(Exp.Frange[0],Exp.Frange[1],Exp.Points)
    ttdo=[]#Works to do in parallel
    for omega in range(0,len(weight)):
        if np.isclose(weight[omega],0):
            continue
        nx,ny,nz=iwas[omega],jwas[omega],kwas[omega]
        currenttdo=(nx,ny,nz,Blist1,Blist2,h1,hzex,hzey,hzez,dim,Exp.Freq,Exp.Temperature,isx,isy,isz,eta)
        ttdo.append(currenttdo)
    with threadpool_limits(limits=1,user_api='blas'):
        partresult=Parallel(n_jobs=-3,backend="loky")(delayed(Omegaparal)(t) for t in ttdo)
    #Calculate over the triangles
    nodes=len(partresult)
    mtrans=0
    if nodes>0:
        mtrans=max([len(res[0]) for res in partresult])
    allres=np.zeros((nodes,mtrans),dtype=np.float64)
    allint=np.zeros((nodes,mtrans),dtype=np.float64)
    ntrans=np.zeros(nodes,dtype=np.int32)
    for ide,(Bv,Iv) in enumerate(partresult):
        na=len(Bv)
        ntrans[ide]=na
        if na>0:
            allres[ide,:na]=Bv
            allint[ide,:na]=Iv
    sketch=np.zeros(Exp.Points)
    Bmin=Exp.Frange[0]
    dB=(Exp.Frange[1]-Exp.Frange[0])/(Exp.Points-1)
    Caltriangle(sketch,Bmin,dB,allres,allint,ntrans,hulk,weight)
    #Convolution of the function to create the derivated spectrum
    espectotal=Voigtconv(sketch,dB,Ham.Hpp)
    if is_notebook():
        #Rotations
        direct=[]
        theta=np.linspace(0,180,181)
        phi=np.deg2rad(phi)
        theta=np.deg2rad(theta)
        for alfa in theta:
            nx=np.sin(alfa)*np.cos(phi)
            ny=np.sin(alfa)*np.sin(phi)
            nz=np.cos(alfa)
            nd=np.array([nx,ny,nz])
            nd=nd/np.linalg.norm(nd)
            direct.append(nd)
        fpoints=1000
        cpoints=500
        Blist3=np.linspace(Exp.Frange[0],Exp.Frange[1],cpoints)
        Blist4=np.linspace(Exp.Frange[0],Exp.Frange[1],fpoints)
        ZElist=None
        ZVlist=None
        anglexva=[]
        fieldy=[]
        intval=[]
        for ang,ne in enumerate(direct):
            nx,ny,nz=ne
            Elist3,Vlist3,h2=Padaptarray(Blist3,h1,hzex,hzey,hzez,nx,ny,nz)
            splines=cubichers(Blist3,Elist3,axis=0)
            Elist4=splines(Blist4)
            refil,intfil=Nresina(Blist4,Blist3,Elist4,Vlist3,dim,Exp.Freq,isx,isy,isz,nx,ny,nz,Exp.Temperature,h2)
            if ang==0: 
                ZElist=Elist3
                ZVlist=Vlist3
            if len(refil)>0:
                anglexva.extend([theta[ang]]*len(refil))
                fieldy.extend(refil)
                intval.extend(intfil)
        threshold=0.3
        anglex=np.array(anglexva)*180/np.pi
        fieldey=np.array(fieldy)
        intens=np.array(intval)
        imax=np.max(intens)
        if imax>0:
            normit=intens/imax
        else:
            normit=intens
        formask=normit<=threshold
        forx=anglex[formask]
        fory=fieldey[formask]
        formask=normit<=threshold
        allmask=normit>threshold
        slit,nlit,llit,transitions=Msmi(Ham.I,Ham.S,Ham.L)
        fpoints=500
        rfield=[]
        if orient=='X':
            alabel={'X':(1,0,0,hzex)}
        if orient=='Y':
            alabel={'Y':(0,1,0,hzey)}
        if orient=='Z':
            alabel={'Z':(0,0,1,hzez)}
        for lab,(nx,ny,nz,hop) in alabel.items():
            Elist5,Vlist5=ZElist,ZVlist
            maxvec=Vlist5[-1]
            maxvec=Fieldframe(maxvec,Exp.Fdirection,Ham.S,Ham.I)
            curvebasis=Assingstatestobasis(maxvec)
            resonants=[]
            for i in range(dim):
                for j in range(i+1,dim):                
                    diffv=np.abs(Elist5[:,j]-Elist5[:,i])-Exp.Freq
                    for k in range(len(diffv)-1):
                        if (diffv[k]*diffv[k+1]<=0.0) and (diffv[k]!=diffv[k+1]):
                            def deltaE(b,i=i,j=j):
                                En=np.linalg.eigvalsh(h1+h2*b)
                                return En[j]-En[i]-Exp.Freq
                            try:
                                res=sci.optimize.brentq(deltaE,Blist3[k],Blist3[k+1],xtol=1e-9)
                            except ValueError:
                                t=-diffv[k]/(diffv[k+1]-diffv[k])
                                res=Blist3[k]+(t*(Blist3[k+1]-Blist3[k]))
                            if res>Blist3[0]+2:
                                Eres,Vres=np.linalg.eigh(h1+h2*res)
                                localbasis=Assingstatestobasis(Fieldframe(Vres,[nx,ny,nz],Ham.S,Ham.I))
                                basis1,basis2=localbasis[i],localbasis[j]
                                pair=tuple(sorted((basis1,basis2)))
                                ms1,ms2=slit[basis1],slit[basis2]
                                mi1,mi2=nlit[basis1],nlit[basis2]
                                dms=np.abs(ms1-ms2)
                                dmi=np.abs(mi1-mi2)
                                if np.isclose(dms,1) and np.isclose(dmi,0):
                                    ttyp="Allowed"
                                elif np.isclose(dms,2):
                                    ttyp="Forbidden (2)"
                                elif np.isclose(dms,3):
                                    ttyp="Forbidden (3)"
                                elif not np.isclose(dmi,0):
                                    ttyp="Forbidden (N)"
                                else:
                                    ttyp="Forbidden"
                                #Transition probability with B1 perpendicular to B for the relevance of the resonant field
                                vi,vj=Vlist5[k,:,i],Vlist5[k,:,j]
                                T=np.array([vj.conj()@op@vi for op in (isx,isy,isz)])
                                prob=float(np.real(np.sum(np.abs(T)**2)-np.abs(nx*T[0]+ny*T[1]+nz*T[2])**2))
                                state1=Getlabel(basis1,slit,nlit,llit,Ham.L,Ham.I)
                                state2=Getlabel(basis2,slit,nlit,llit,Ham.L,Ham.I)
                                resonants.append({'field': res,'inx': (i, j),'bainx': (basis1,basis2),'type': ttyp,'transition': f"{state1} <-> {state2}"})
        for elk in range(0,len(Elist5[0])):
            basidx=curvebasis[elk]
            labelr=Getlabel(basidx,slit,nlit,llit,Ham.L,Ham.I)

        if Mcolor:
            import plotly.graph_objects as pgo
            import plotly.colors as pc
            from plotly.subplots import make_subplots
            fig=make_subplots(rows=3,cols=1,shared_xaxes=True,vertical_spacing=0.02)
            fig.add_trace(pgo.Scatter(x=espac1, y=espectotal,mode='lines',line=dict(color='navy',width=1.5),name='EPR Spectrum'),row=1,col=1)
            fig.add_trace(pgo.Scatter(x=fieldey[formask],y=anglex[formask],mode='markers',marker=dict(size=3,color='rgba(0,0,0,0.2)'),name='Forbidden'),row=2,col=1)
            fig.add_trace(pgo.Scatter(x=fieldey[allmask], y=anglex[allmask],mode='markers',marker=dict(size=4,color='rgba(0,0,0,0.8)'),name='Allowed'),row=2,col=1)
            poin,lev=Elist5.shape
            pointlabels=np.zeros((poin,lev),dtype=int)
            for k in range(poin):
                localbasis=Assingstatestobasis(Fieldframe(Vlist5[k],[nx,ny,nz],Ham.S,Ham.I))
                for elk in range(lev):
                    pointlabels[k,elk]=localbasis[elk]
            col=pc.sample_colorscale('Viridis',[k/(lev-1) for k in range(lev)])
            legended=set()
            for elk in range(lev):
                accbasis=pointlabels[0,elk]
                sstart=0
                erfd=0

                for k in range(1,poin):
                    changec=(pointlabels[k,elk]!=accbasis)
                    islast=(k==poin-1)
                    isfirst=(accbasis not in legended)
                    if changec or islast:
                        lasti=k+1
                        labelr=Getlabel(accbasis,slit,nlit,llit,Ham.L,Ham.I)
                        fig.add_trace(pgo.Scatter(x=Blist3[sstart:lasti],y=Elist5[sstart:lasti,elk],mode='lines',line=dict(color=col[accbasis],width=2),
                            name=labelr,showlegend=(accbasis not in legended),legendgroup="En",legendgrouptitle_text=("Energies" if isfirst and erfd==0 else None)),row=3,col=1)
                        legended.add(accbasis)
                        sstart=k
                        erfd+=1
                        accbasis=pointlabels[k,elk]
            for r in resonants:
                fv=r['field']
                idi,idj=r['inx']
                eni=np.interp(fv,Blist3,Elist5[:,idi])
                enj=np.interp(fv,Blist3,Elist5[:,idj])
                if r['type'] == 'Allowed':
                    fig.add_vline(x=fv,line_width=2,line_dash="dash",line_color='green',row="all")
                    fig.add_trace(pgo.Scatter(x=[fv,fv],y=[eni,enj],mode='lines+markers',line_width=2,line=dict(color='red'),marker=dict(size=4),showlegend=False,name=f"Field: {fv:.2f} mT"),row=3,col=1)
                else:
                    fig.add_trace(pgo.Scatter(x=[fv, fv],y=[eni,enj],mode='lines',line_width=2,line=dict(color='gray',width=1.5,dash='dot'),showlegend=False,name=f"Field: {fv:.2f} mT"),row=3,col=1)
                i+=1
            fig.update_layout(height=1200,width=900,showlegend=True,template="plotly_white",margin=dict(l=70,r=40,t=60,b=60))
            fig.update_xaxes(showline=True,linewidth=2,linecolor='black',mirror=True,showgrid=True,gridcolor='rgba(230,230,230,0.8)')
            fig.update_yaxes(showline=True,linewidth=2,linecolor='black',mirror=True,showgrid=True,gridcolor='rgba(230,230,230,0.8)')
            fig.update_xaxes(title_text="Field [mT]",range=[Exp.Frange[0],Exp.Frange[1]],row=3,col=1,showline=True,linecolor='black',mirror=True)
            fig.update_yaxes(title_text="Counts [A. U.]",row=1,col=1,showline=True,linecolor='black',mirror=True)
            fig.update_yaxes(title_text="Angle θ (°)",range=[0,180],dtick=30,row=2,col=1)
            fig.update_yaxes(title_text="Energy [GHz]",row=3,col=1)
            fig.show()   
        else:
            import plotly.graph_objects as pgo
            import plotly.colors as pc
            from plotly.subplots import make_subplots
            fig=make_subplots(rows=3,cols=1,shared_xaxes=True,vertical_spacing=0.02)
            fig.add_trace(pgo.Scatter(x=espac1, y=espectotal,mode='lines',line=dict(color='navy',width=1.5),name='EPR Spectrum'),row=1,col=1)
            fig.add_trace(pgo.Scatter(x=fieldey[formask],y=anglex[formask],mode='markers',marker=dict(size=3,color='rgba(0,0,0,0.2)'),name='Forbidden'),row=2,col=1)
            fig.add_trace(pgo.Scatter(x=fieldey[allmask], y=anglex[allmask],mode='markers',marker=dict(size=4,color='rgba(0,0,0,0.8)'),name='Allowed'),row=2,col=1)
            elk=0
            col=pc.sample_colorscale('Viridis',[k/(len(Elist5[0])-1) for k in range(len(Elist5[0]))])
            coel=pc.sample_colorscale('Jet',[k/(len(Elist5[0])-1) for k in range(len(Elist5[0]))])
            for elk in range(0,len(Elist5[0])):
                basidx=curvebasis[elk]
                labelr=Getlabel(basidx,slit,nlit,llit,Ham.L,Ham.I)
                fig.add_trace(pgo.Scatter(x=Blist3,y=Elist5[:,elk],mode='lines',line=dict(color=col[elk]),name=labelr,legendgroup="En",legendgrouptitle_text="Energies",legend="legend"),row=3,col=1)

            for r in resonants:
                fv=r['field']
                idi,idj=r['inx']
                eni=np.interp(fv,Blist3,Elist5[:,idi])
                enj=np.interp(fv,Blist3,Elist5[:,idj])
                if r['type'] == 'Allowed':
                    fig.add_vline(x=fv,line_width=2,line_dash="dash",line_color='green',row="all")
                    fig.add_trace(pgo.Scatter(x=[fv,fv],y=[eni,enj],mode='lines+markers',line_width=2,line=dict(color='red'),marker=dict(size=4),showlegend=False,name=f"Field: {fv:.2f} mT"),row=3,col=1)
                else:
                    fig.add_trace(pgo.Scatter(x=[fv, fv],y=[eni,enj],mode='lines',line_width=2,line=dict(color='gray',width=1.5,dash='dot'),showlegend=False,name=f"Field: {fv:.2f} mT"),row=3,col=1)
                i+=1
            fig.update_layout(height=1200,width=900,showlegend=True,template="plotly_white",margin=dict(l=70,r=40,t=60,b=60))
            fig.update_xaxes(showline=True,linewidth=2,linecolor='black',mirror=True,showgrid=True,gridcolor='rgba(230,230,230,0.8)')
            fig.update_yaxes(showline=True,linewidth=2,linecolor='black',mirror=True,showgrid=True,gridcolor='rgba(230,230,230,0.8)')
            fig.update_xaxes(title_text="Field [mT]",range=[Exp.Frange[0],Exp.Frange[1]],row=3,col=1,showline=True,linecolor='black',mirror=True)
            fig.update_yaxes(title_text="Counts [A. U.]",row=1,col=1,showline=True,linecolor='black',mirror=True)
            fig.update_yaxes(title_text="Angle θ (°)",range=[0,180],dtick=30,row=2,col=1)
            fig.update_yaxes(title_text="Energy [GHz]",row=3,col=1)
            fig.show()   
    else:
        if Mcolor:
            fig,axs=plt.subplots(3,1,figsize=(10,14),sharex=True)
            axs[0].plot(espac1,espectotal,color='navy',label='EPR Spectrum')
            formatter=EngFormatter(sep='') 
            axs[0].yaxis.set_major_formatter(formatter)
            axs[0].set_ylabel('Counts [U. A.]',fontsize=14)
            axs[0].tick_params(axis='x',labelbottom=False)
            axs[0].set_xlim(Exp.Frange[0], Exp.Frange[1])
            axs[0].legend()
            axs[0].grid()
            #Rotations
            direct=[]
            theta=np.linspace(0,180,181)
            phi=np.deg2rad(phi)
            theta=np.deg2rad(theta)
            for alfa in theta:
                nx=np.sin(alfa)*np.cos(phi)
                ny=np.sin(alfa)*np.sin(phi)
                nz=np.cos(alfa)
                nd=np.array([nx,ny,nz])
                nd=nd/np.linalg.norm(nd)
                direct.append(nd)
            fpoints=1000
            cpoints=500
            Blist3=np.linspace(Exp.Frange[0],Exp.Frange[1],cpoints)
            Blist4=np.linspace(Exp.Frange[0],Exp.Frange[1],fpoints)
            ZElist=None
            ZVlist=None
            anglexva=[]
            fieldy=[]
            intval=[]
            for ang,ne in enumerate(direct):
                nx,ny,nz=ne
                Elist3,Vlist3,h2=Padaptarray(Blist3,h1,hzex,hzey,hzez,nx,ny,nz)
                splines=cubichers(Blist3,Elist3,axis=0)
                Elist4=splines(Blist4)
                refil,intfil=Nresina(Blist4,Blist3,Elist4,Vlist3,dim,Exp.Freq,isx,isy,isz,nx,ny,nz,Exp.Temperature,h2)
                if ang==0: 
                    ZElist=Elist3
                    ZVlist=Vlist3
                if len(refil)>0:
                    anglexva.extend([theta[ang]]*len(refil))
                    fieldy.extend(refil)
                    intval.extend(intfil)
            threshold=0.3
            anglex=np.array(anglexva)*180/np.pi
            fieldey=np.array(fieldy)
            intens=np.array(intval)
            imax=np.max(intens)
            if imax>0:
                normit=intens/imax
            else:
                normit=intens
            formask=normit<=threshold
            forx=anglex[formask]
            fory=fieldey[formask]
            formask=normit<=threshold
            axs[1].set_xlim(Exp.Frange[0],Exp.Frange[1])
            axs[1].scatter(fieldey[formask],anglex[formask],s=0.5,color='black',alpha=0.1,label='Forbidden')
            
            allmask=normit>threshold
            axs[1].scatter(fieldey[allmask],anglex[allmask],s=1.0,color='black',alpha=0.8,label='Allowed')
            axs[1].set_ylabel(r'Angle $\theta$ ($^{\circ}$)',fontsize=14)
            axs[1].set_ylim(0,180)
            axs[1].set_yticks(np.arange(0,181,30))
            axs[1].tick_params(axis='x',labelbottom=False)
            axs[1].legend()
            axs[1].grid(True)
            slit,nlit,llit,transitions=Msmi(Ham.I,Ham.S,Ham.L)
            fpoints=500
            rfield=[]
            if orient=='X':
                alabel={'X':(1,0,0,hzex)}
            if orient=='Y':
                alabel={'Y':(0,1,0,hzey)}
            if orient=='Z':
                alabel={'Z':(0,0,1,hzez)}
            for lab,(nx,ny,nz,hop) in alabel.items():
                Elist5,Vlist5=ZElist,ZVlist
                maxvec=Vlist5[-1]
                maxvec=Fieldframe(maxvec,Exp.Fdirection,Ham.S,Ham.I)
                curvebasis=Assingstatestobasis(maxvec)
                resonants=[]
                for i in range(dim):
                    for j in range(i+1,dim):                
                        diffv=np.abs(Elist5[:,j]-Elist5[:,i])-Exp.Freq
                        for k in range(len(diffv)-1):
                            if (diffv[k]*diffv[k+1]<=0.0) and (diffv[k]!=diffv[k+1]):
                                def deltaE(b,i=i,j=j):
                                    En=np.linalg.eigvalsh(h1+h2*b)
                                    return En[j]-En[i]-Exp.Freq
                                try:
                                    res=sci.optimize.brentq(deltaE,Blist3[k],Blist3[k+1],xtol=1e-9)
                                except ValueError:
                                    t=-diffv[k]/(diffv[k+1]-diffv[k])
                                    res=Blist3[k]+(t*(Blist3[k+1]-Blist3[k]))
                                if res>Blist3[0]+2:
                                    Eres,Vres=np.linalg.eigh(h1+h2*res)
                                    localbasis=Assingstatestobasis(Fieldframe(Vres,[nx,ny,nz],Ham.S,Ham.I))
                                    basis1,basis2=localbasis[i],localbasis[j]
                                    pair=tuple(sorted((basis1,basis2)))
                                    ms1,ms2=slit[basis1],slit[basis2]
                                    mi1,mi2=nlit[basis1],nlit[basis2]
                                    dms=np.abs(ms1-ms2)
                                    dmi=np.abs(mi1-mi2)
                                    if np.isclose(dms,1) and np.isclose(dmi,0):
                                        ttyp="Allowed"
                                    elif np.isclose(dms,2):
                                        ttyp="Forbidden (2)"
                                    elif np.isclose(dms,3):
                                        ttyp="Forbidden (3)"
                                    elif not np.isclose(dmi,0):
                                        ttyp="Forbidden (N)"
                                    else:
                                        ttyp="Forbidden"
                                    #Transition probability with B1 perpendicular to B for the relevance of the resonant field
                                    vi,vj=Vlist5[k,:,i],Vlist5[k,:,j]
                                    T=np.array([vj.conj()@op@vi for op in (isx,isy,isz)])
                                    prob=float(np.real(np.sum(np.abs(T)**2)-np.abs(nx*T[0]+ny*T[1]+nz*T[2])**2))
                                    state1=Getlabel(basis1,slit,nlit,llit,Ham.L,Ham.I)
                                    state2=Getlabel(basis2,slit,nlit,llit,Ham.L,Ham.I)
                                    resonants.append({'field': res,'inx': (i, j),'bainx': (basis1,basis2),'type': ttyp,'transition': f"{state1} <-> {state2}"})
        
            poin,lev=Elist5.shape
            pointlabels=np.zeros((poin,lev),dtype=int)
            for k in range(poin):
                localbasis=Assingstatestobasis(Fieldframe(Vlist5[k],[nx,ny,nz],Ham.S,Ham.I))
                for elk in range(lev):
                    pointlabels[k,elk]=localbasis[elk]
            
            axs[2].set_xlim(Exp.Frange[0],Exp.Frange[1])
            axs[2].set_xlabel('Field [mT]',fontsize=14)
            axs[2].set_ylabel('Energy [GHz]',fontsize=14)
            
            axs[2].grid()
            
            cmap=plt.cm.viridis(np.linspace(0,1,lev))
            legended=set()
            for elk in range(lev):
                accbasis=pointlabels[0,elk]
                sstart=0
                for k in range(1,poin):
                    changec=(pointlabels[k,elk]!=accbasis)
                    islast=(k==poin-1)
                    if changec or islast:
                        lasti=k+1
                        labelr=Getlabel(accbasis,slit,nlit,llit,Ham.L,Ham.I)
                        axs[2].plot(Blist3[sstart:lasti],Elist5[sstart:lasti,elk],color=cmap[accbasis],label=(labelr if accbasis not in legended else None))
                        legended.add(accbasis)
                        sstart=k
                        accbasis=pointlabels[k,elk]
            axs[2].legend()
            for r in resonants:
                fv=r['field']
                idi,idj=r['inx']
                eni=np.interp(fv,Blist3,Elist5[:,idi])
                enj=np.interp(fv,Blist3,Elist5[:,idj])
                if r['type']=='Allowed':
                    axs[0].axvline(x=fv,color='green',linestyle='--',linewidth=2.5,alpha=0.6,zorder=20)
                    axs[1].axvline(x=fv,color='green',linestyle='--',linewidth=2.5,alpha=0.6,zorder=20)
                    axs[2].axvline(x=fv,color='green',linestyle='--',linewidth=2.5,alpha=0.6,zorder=20)
                    axs[2].vlines(x=fv,ymin=eni,ymax=enj,color='green',linewidth=2.5,zorder=15)
                else:
                    axs[2].vlines(fv,ymin=eni,ymax=enj,color='grey')
            fig.subplots_adjust(hspace=0.04)
            plt.show()
        else:
            fig,axs=plt.subplots(3,1,figsize=(12,13),sharex=True)
            axs[0].plot(espac1,espectotal,color='navy',label='EPR Spectrum')
            formatter=EngFormatter(sep='') 
            axs[0].yaxis.set_major_formatter(formatter)
            axs[0].set_ylabel('Counts [U. A.]',fontsize=14)
            axs[0].tick_params(axis='x',labelbottom=False)
            axs[0].set_xlim(Exp.Frange[0], Exp.Frange[1])
            axs[0].legend()
            axs[0].grid()
            #Rotations
            direct=[]
            theta=np.linspace(0,180,181)
            phi=np.deg2rad(phi)
            theta=np.deg2rad(theta)
            for alfa in theta:
                nx=np.sin(alfa)*np.cos(phi)
                ny=np.sin(alfa)*np.sin(phi)
                nz=np.cos(alfa)
                nd=np.array([nx,ny,nz])
                nd=nd/np.linalg.norm(nd)
                direct.append(nd)
            fpoints=1000
            cpoints=500
            Blist3=np.linspace(Exp.Frange[0],Exp.Frange[1],cpoints)
            Blist4=np.linspace(Exp.Frange[0],Exp.Frange[1],fpoints)
            ZElist=None
            ZVlist=None
            anglexva=[]
            fieldy=[]
            intval=[]
            for ang,ne in enumerate(direct):
                nx,ny,nz=ne
                Elist3,Vlist3,h2=Padaptarray(Blist3,h1,hzex,hzey,hzez,nx,ny,nz)
                splines=cubichers(Blist3,Elist3,axis=0)
                Elist4=splines(Blist4)
                refil,intfil=Nresina(Blist4,Blist3,Elist4,Vlist3,dim,Exp.Freq,isx,isy,isz,nx,ny,nz,Exp.Temperature,h2)
                if ang==0: 
                    ZElist=Elist3
                    ZVlist=Vlist3
                if len(refil)>0:
                    anglexva.extend([theta[ang]]*len(refil))
                    fieldy.extend(refil)
                    intval.extend(intfil)
            threshold=0.3
            anglex=np.array(anglexva)*180/np.pi
            fieldey=np.array(fieldy)
            intens=np.array(intval)
            imax=np.max(intens)
            if imax>0:
                normit=intens/imax
            else:
                normit=intens
            formask=normit<=threshold
            forx=anglex[formask]
            fory=fieldey[formask]
            formask=normit<=threshold
            axs[1].set_xlim(Exp.Frange[0],Exp.Frange[1])
            axs[1].scatter(fieldey[formask],anglex[formask],s=0.5,color='black',alpha=0.1,label='Forbidden')
            allmask=normit>threshold
            axs[1].scatter(fieldey[allmask],anglex[allmask],s=1.0,color='black',alpha=0.8,label='Allowed')
            axs[1].set_ylabel(r'Angle $\theta$ ($^{\circ}$)',fontsize=14)
            axs[1].set_ylim(0,180)
            axs[1].set_yticks(np.arange(0,181,30))
            axs[1].tick_params(axis='x',labelbottom=False)
            axs[1].legend()
            axs[1].grid(True)
            slit,nlit,llit,transitions=Msmi(Ham.I,Ham.S,Ham.L)
            fpoints=500
            rfield=[]
            if orient=='X':
                alabel={'X':(1,0,0,hzex)}
            if orient=='Y':
                alabel={'Y':(0,1,0,hzey)}
            if orient=='Z':
                alabel={'Z':(0,0,1,hzez)}
            for lab,(nx,ny,nz,hop) in alabel.items():
                Elist5,Vlist5=ZElist,ZVlist
                maxvec=Vlist5[-1]
                maxvec=Fieldframe(maxvec,Exp.Fdirection,Ham.S,Ham.I)
                curvebasis=Assingstatestobasis(maxvec)
                resonants=[]
                for i in range(dim):
                    for j in range(i+1,dim):                
                        diffv=np.abs(Elist5[:,j]-Elist5[:,i])-Exp.Freq
                        for k in range(len(diffv)-1):
                            if (diffv[k]*diffv[k+1]<=0.0) and (diffv[k]!=diffv[k+1]):
                                def deltaE(b,i=i,j=j):
                                    En=np.linalg.eigvalsh(h1+h2*b)
                                    return En[j]-En[i]-Exp.Freq
                                try:
                                    res=sci.optimize.brentq(deltaE,Blist3[k],Blist3[k+1],xtol=1e-9)
                                except ValueError:
                                    t=-diffv[k]/(diffv[k+1]-diffv[k])
                                    res=Blist3[k]+(t*(Blist3[k+1]-Blist3[k]))
                                if res>Blist3[0]+2:
                                    Eres,Vres=np.linalg.eigh(h1+h2*res)
                                    localbasis=Assingstatestobasis(Fieldframe(Vres,[nx,ny,nz],Ham.S,Ham.I))
                                    basis1,basis2=localbasis[i],localbasis[j]
                                    pair=tuple(sorted((basis1,basis2)))
                                    ms1,ms2=slit[basis1],slit[basis2]
                                    mi1,mi2=nlit[basis1],nlit[basis2]
                                    dms=np.abs(ms1-ms2)
                                    dmi=np.abs(mi1-mi2)
                                    if np.isclose(dms,1) and np.isclose(dmi,0):
                                        ttyp="Allowed"
                                    elif np.isclose(dms,2):
                                        ttyp="Forbidden (2)"
                                    elif np.isclose(dms,3):
                                        ttyp="Forbidden (3)"
                                    elif not np.isclose(dmi,0):
                                        ttyp="Forbidden (N)"
                                    else:
                                        ttyp="Forbidden"
                                    #Transition probability with B1 perpendicular to B for the relevance of the resonant field
                                    vi,vj=Vlist5[k,:,i],Vlist5[k,:,j]
                                    T=np.array([vj.conj()@op@vi for op in (isx,isy,isz)])
                                    prob=float(np.real(np.sum(np.abs(T)**2)-np.abs(nx*T[0]+ny*T[1]+nz*T[2])**2))
                                    state1=Getlabel(basis1,slit,nlit,llit,Ham.L,Ham.I)
                                    state2=Getlabel(basis2,slit,nlit,llit,Ham.L,Ham.I)
                                    resonants.append({'field': res,'inx': (i, j),'bainx': (basis1,basis2),'type': ttyp,'transition': f"{state1} <-> {state2}"})
        
            axs[2].set_xlim(Exp.Frange[0],Exp.Frange[1])
            axs[2].set_xlabel('Field [mT]',fontsize=14)
            axs[2].set_ylabel('Energy [GHz]',fontsize=14)
            axs[2].grid()
            for elk in range(0,len(Elist5[0])):
                basidx=curvebasis[elk]
                labelr=Getlabel(basidx,slit,nlit,llit,Ham.L,Ham.I)
                axs[2].plot(Blist3,Elist5[:,elk],label=labelr)
            axs[2].legend()
            for r in resonants:
                fv=r['field']
                idi,idj=r['inx']
                eni=np.interp(fv,Blist3,Elist5[:,idi])
                enj=np.interp(fv,Blist3,Elist5[:,idj])
                if r['type']=='Allowed':
                    axs[0].axvline(x=fv,color='green',linestyle='--',linewidth=2.5,alpha=0.6,zorder=20)
                    axs[1].axvline(x=fv,color='green',linestyle='--',linewidth=2.5,alpha=0.6,zorder=20)
                    axs[2].axvline(x=fv,color='green',linestyle='--',linewidth=2.5,alpha=0.6,zorder=20)
                    axs[2].vlines(x=fv,ymin=eni,ymax=enj,color='green',linewidth=2.5,zorder=15)
                else:
                    axs[2].vlines(fv,ymin=eni,ymax=enj,color='grey')
            fig.subplots_adjust(hspace=0.04)
            plt.show()
    return espac1,espectotal

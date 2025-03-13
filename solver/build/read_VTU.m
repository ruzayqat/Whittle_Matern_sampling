clc
close all
clear

% Determine where your m-file's folder is.
folder = fileparts(which(mfilename)); 
% Add that folder plus all subfolders to the path.
addpath(genpath(folder));


[datP,datC] = readVTU("outputs_0/solution_00.0.vtu");

function [datP,datC] = readVTU(vtu_adr)
% clc; clear all; vtu_adr = 'Re200_35G_1.vtu';
    vtu = textscan(fopen(vtu_adr,'r'),'%s','Delimiter','\n');
    vtu = vtu{1,1};
    Ne = 0;
    for i=1:numel(vtu)
        if contains(vtu{i,1},'<DataArray type="Float32" NumberOfComponents="3" format="binary">')
            if contains(vtu{i-1,1},'<Points>') == 1
                Ne = Ne+1;
            end
        end
    end
    Np_e = zeros(Ne,1); Nc_e = zeros(Ne,1);
    count = 1;
    for i=1:numel(vtu)
        if contains(vtu{i,1},'<Piece')
            Np_e(count) = str2double(extractBetween(vtu{i,1},'NumberOfPoints="','" '));
            Nc_e(count) = str2double(extractBetween(vtu{i,1},'NumberOfCells="','" >'));
            count = count+1;
        end
    end
    Np = sum(Np_e);
    Nc = sum(Nc_e);
    Nv = 2; 
    for i=1:numel(vtu)
        if contains(vtu{i,1},'<DataArray type="Float32"')
            Nv=Nv+1;
        elseif contains(vtu{i,1},'</Piece>')
            break
        end
    end
    datP = zeros(Np,Nv);
    for i=1:numel(vtu)
        if contains(vtu{i,1},'"connectivity"') == 1
            Nc_c = numel(str2num(vtu{i+1,1}));
            break
        end
    end
    datC = zeros(Nc,Nc_c);
    PE = 0; CE = 0;
    Npce = 1; Npct = 0;
    Nec = 1;
    Ncce = 1; Ncct = 0;
    for i=1:numel(vtu)
        if PE == 1 && Npce<=Np_e(Nec)
            datP(Npct+Npce,1:3) = bin2dec(vtu{i,1});
            Npce = Npce+1;
        end
        if CE == 1 && Ncce<=Nc_e(Nec-1)
            datC(Ncct+Ncce,1:Nc_c) = str2num(vtu{i,1})+Npct-Np_e(Nec-1)+1;
            Ncce = Ncce+1;
        end
        if PE == 1 && Npce == Np_e(Nec)+1
            PE = 0;
            Npct = Npct+Npce-1;
            Nec = Nec+1;
            Npce=1;
        end
        if CE == 1 && Ncce == Nc_e(Nec-1)+1
            CE = 0;
            Ncct = Ncct+Ncce-1;
            Ncce=1;
        end
        if contains(vtu{i,1},'<DataArray type="Float32" NumberOfComponents="3" format="binary">') == 1
            if contains(vtu{i-1,1},'<Points>') == 1
                PE = 1;
            end
        end
        if PE == 0
            if contains(vtu{i,1},'</Cells>')
                for j=1:Nv-3
                    datP(Npct-Np_e(Nec-1)+1:Npct,3+j) = str2num(vtu{i+j*3,1});
                end
            end
            if contains(vtu{i,1},'"connectivity"') == 1
                CE = 1;
            end
        end
    end
    
    if all(datP(:,3)==0)
        datP(:,3) = [];
    end
end
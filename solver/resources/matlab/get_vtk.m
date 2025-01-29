function get_vtk(filename)

fileID = fopen(append(filename, ".vtk"),'w');
fprintf(fileID, "# vtk DataFile Version 3.0\n");
fprintf(fileID, "tri, Created by matlab\n");
fprintf(fileID, "ASCII\n");
fprintf(fileID, "DATASET UNSTRUCTURED_GRID\n");

file_node = fopen(append(filename, ".1.node"),'r');
n_node = fscanf(file_node,'%d',1);
temp = fscanf(file_node,'%d',3);
fprintf(fileID, "POINTS %d double\n", n_node);
for i = 1:n_node
    node_index = fscanf(file_node,'%d',1);
    x = fscanf(file_node,'%lf',1);
    y = fscanf(file_node,'%lf',1);
    temp = fscanf(file_node, '%d',1);
    fprintf(fileID, "%12.16f %12.16f 0\n", x, y);
end
fclose(file_node);
fprintf(fileID,"\n");

file_ele = fopen(append(filename, ".1.ele"),'r');
n_ele = fscanf(file_ele,'%d',1);
temp  = fscanf(file_ele,'%d',2);
fprintf(fileID, "CELLS %d %d\n", n_ele, 4 * n_ele);
for i = 1:n_ele
    temp = fscanf(file_ele,'%d',1);
    ind1 = fscanf(file_ele,'%d',1);
    ind2 = fscanf(file_ele,'%d',1);
    ind3 = fscanf(file_ele,'%d',1);
    fprintf(fileID, "3 %d %d %d\n", ind1, ind2, ind3);
end
fclose(file_ele);
fprintf(fileID,"\n");

fprintf(fileID, "CELL_TYPES %d\n", n_ele);
for i=1:n_ele
    fprintf(fileID, "5\n");
end
fprintf(fileID,"\n");

fprintf(fileID, "CELL_DATA %d\n", n_ele);
fprintf(fileID, "SCALARS CellEntityIds int 1\n");
fprintf(fileID, "LOOKUP_TABLE default\n");
for i = 1:n_ele
    fprintf(fileID, "1\n");
end

fclose(fileID);


end


function rosmsgOut = Image(slBusIn, rosmsgOut)
%#codegen
%   Copyright 2021 The MathWorks, Inc.
    rosmsgOut.Header = bus_conv_fcns.ros.busToMsg.std_msgs.Header(slBusIn.Header,rosmsgOut.Header(1));
    rosmsgOut.Height = uint32(slBusIn.Height);
    rosmsgOut.Width = uint32(slBusIn.Width);
    rosmsgOut.Encoding = char(slBusIn.Encoding);
    if slBusIn.Encoding_SL_Info.CurrentLength < numel(slBusIn.Encoding)
    rosmsgOut.Encoding(slBusIn.Encoding_SL_Info.CurrentLength+1:numel(slBusIn.Encoding)) = [];
    end
    rosmsgOut.IsBigendian = uint8(slBusIn.IsBigendian);
    rosmsgOut.Step = uint32(slBusIn.Step);
    rosmsgOut.Data = uint8(slBusIn.Data(1:slBusIn.Data_SL_Info.CurrentLength));
end
